from __future__ import annotations

import gc
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class DistillConfig:

    rank: int = 64                 
    alpha: float = None            

    dropout: float = 0.0
    target_substrings: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj", "dense",   
        "gate_proj", "up_proj", "down_proj", "fc1", "fc2",  
    )
    skip_substrings: tuple = ("lm_head", "embed_tokens")

    

    

    moe_expert_mode: str = "per_expert"
    expert_marker: str = ".experts."   
    top_experts: dict = None           
    layer_keep: tuple = None           

    num_steps: int = 1000
    learning_rate: float = 5e-5
    max_seq_length: int = 128
    batch_size: int = 8            
    grad_accum: int = 8
    grad_clip: float = 1.0

    distill_weight: float = 0.1    
    temperature: float = 1.5
    apiq_init: bool = True         
    log_every: int = 100
    seed: int = 0

    def __post_init__(self):
        if self.alpha is None:     
            self.alpha = 2.0 * self.rank

class LoRALinear(nn.Module):

    def __init__(self, base: nn.Linear, cfg: DistillConfig):
        super().__init__()
        self.base = base
        self.scaling = cfg.alpha / cfg.rank
        self.dropout = nn.Dropout(cfg.dropout)
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.randn(cfg.rank, in_f, device=dev) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_f, cfg.rank, device=dev))
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        A = self.lora_A.to(dtype=x.dtype)
        B = self.lora_B.to(dtype=x.dtype)
        return self.base(x) + self.scaling * (self.dropout(x) @ A.T @ B.T)

    @property
    def weight(self):  
        return self.base.weight

class SharedLoRA(nn.Module):

    def __init__(self, in_f: int, out_f: int, cfg: DistillConfig):
        super().__init__()
        self.scaling = cfg.alpha / cfg.rank
        self.dropout = nn.Dropout(cfg.dropout)
        self.lora_A = nn.Parameter(torch.randn(cfg.rank, in_f) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_f, cfg.rank))

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        A = self.lora_A.to(dtype=x.dtype, device=x.device)
        B = self.lora_B.to(dtype=x.dtype, device=x.device)
        return self.scaling * (self.dropout(x) @ A.T @ B.T)

class ExpertLoRALinear(nn.Module):

    def __init__(self, base: nn.Linear, shared: SharedLoRA, cfg: DistillConfig):
        super().__init__()
        self.base = base
        self.shared = shared
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.shared.delta(x)

    @property
    def weight(self):  
        return self.base.weight

class FusedExpertLoRA(nn.Module):

    def __init__(self, base: nn.Module, hidden: int, cfg: DistillConfig):
        super().__init__()
        self.base = base
        self.scaling = cfg.alpha / cfg.rank
        self.lora_A = nn.Parameter(torch.randn(cfg.rank, hidden) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(hidden, cfg.rank))
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out = self.base(hidden_states, *args, **kwargs)
        A = self.lora_A.to(dtype=hidden_states.dtype, device=hidden_states.device)
        B = self.lora_B.to(dtype=hidden_states.dtype, device=hidden_states.device)
        delta = self.scaling * (hidden_states @ A.T @ B.T)
        if isinstance(out, tuple):
            return (out[0] + delta,) + out[1:]
        return out + delta

def _fused_expert_hidden(mod: nn.Module):
    p3 = [(n, p) for n, p in mod.named_parameters(recurse=False) if p.dim() == 3]
    if not p3:
        return None
    gu = next((p for n, p in p3 if any(k in n for k in ("gate_up", "gate_proj", "up_proj"))), None)
    return (gu if gu is not None else p3[0][1]).shape[-1]

def _wrap_lora(model: nn.Module, cfg: DistillConfig) -> dict:
    stats = {"dense": 0, "expert": 0, "shared": 0, "fused": 0}
    shared_reg: dict = {}   

    if cfg.moe_expert_mode != "skip":
        for name, mod in list(model.named_modules()):
            leaf = name.rsplit(".", 1)[-1]
            if leaf != "experts" and "expert" not in leaf:
                continue
            if isinstance(mod, (FusedExpertLoRA, LoRALinear, ExpertLoRALinear)):
                continue
            hidden = _fused_expert_hidden(mod)
            if hidden is None:
                continue
            parent = model if "." not in name else model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, leaf, FusedExpertLoRA(mod, hidden, cfg))
            stats["fused"] += 1

    for name, mod in list(model.named_modules()):
        if any(s in name for s in cfg.skip_substrings):
            continue
        if not any(s in name for s in cfg.target_substrings):
            continue
        if cfg.layer_keep is not None:                 
            import re as _re
            _m = _re.search(r"\.layers\.(\d+)\.", name)
            if _m is None or int(_m.group(1)) not in cfg.layer_keep:
                continue
        if not isinstance(mod, nn.Linear) or mod.weight.requires_grad:
            continue  
        leaf = name.rsplit(".", 1)[-1]
        parent = model if "." not in name else model.get_submodule(name.rsplit(".", 1)[0])
        is_expert = cfg.expert_marker in name
        if is_expert and cfg.moe_expert_mode == "skip":
            continue
        if is_expert and cfg.moe_expert_mode == "per_expert_topN":
            
            layer_prefix = name.split(cfg.expert_marker)[0]
            try:
                eidx = int(name.split(cfg.expert_marker)[1].split(".")[0])
            except (ValueError, IndexError):
                eidx = -1
            hot = (cfg.top_experts or {}).get(layer_prefix, set())
            if eidx in hot:
                setattr(parent, leaf, LoRALinear(mod, cfg))
                stats["expert_topn"] = stats.get("expert_topn", 0) + 1
            else:
                key = (layer_prefix, leaf, mod.in_features, mod.out_features)
                shared = shared_reg.get(key)
                if shared is None:
                    shared = SharedLoRA(mod.in_features, mod.out_features, cfg).to(mod.weight.device)
                    shared_reg[key] = shared
                    stats["shared"] += 1
                setattr(parent, leaf, ExpertLoRALinear(mod, shared, cfg))
                stats["expert"] += 1
            continue
        if is_expert and cfg.moe_expert_mode == "shared":
            key = (name.split(cfg.expert_marker)[0], leaf, mod.in_features, mod.out_features)
            shared = shared_reg.get(key)
            if shared is None:
                shared = SharedLoRA(mod.in_features, mod.out_features, cfg).to(mod.weight.device)
                shared_reg[key] = shared
                stats["shared"] += 1
            setattr(parent, leaf, ExpertLoRALinear(mod, shared, cfg))
            stats["expert"] += 1
        else:
            setattr(parent, leaf, LoRALinear(mod, cfg))
            stats["dense"] += 1
    return stats

@torch.no_grad()
def _apiq_init(model: nn.Module, teacher: nn.Module, cfg: DistillConfig) -> int:
    tlin = {n: m for n, m in teacher.named_modules() if isinstance(m, nn.Linear)}
    n = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, LoRALinear) or name not in tlin:
            continue
        if cfg.expert_marker in name:
            continue  
        try:
            E = (tlin[name].weight.data.float() - mod.base.weight.data.float())
            out_f, in_f = E.shape
            q = min(cfg.rank + 8, min(out_f, in_f) - 1)
            if q < 2:
                continue
            U, S, V = torch.svd_lowrank(E.cpu(), q=q)  
            r = min(cfg.rank, S.numel())
            B_init = U[:, :r] * S[:r].sqrt().unsqueeze(0)        
            A_init = S[:r].sqrt().unsqueeze(-1) * V[:, :r].T     
            mod.lora_B.data.copy_(B_init.to(mod.lora_B.device, mod.lora_B.dtype))
            mod.lora_A.data.copy_(A_init.to(mod.lora_A.device, mod.lora_A.dtype))
            n += 1
        except RuntimeError:
            continue  
    return n

def _lora_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]

def distill(student: nn.Module, teacher, corpus: list[str], tokenizer,
            cfg: DistillConfig | None = None, verbose: bool = True) -> nn.Module:
    cfg = cfg or DistillConfig()
    dev = next(student.parameters()).device

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    for p in student.parameters():                       
        p.requires_grad = False
    st = _wrap_lora(student, cfg)
    nwrapped = st["dense"] + st["expert"] + st["fused"]
    if verbose:
        print(f"[distill] wrapped {nwrapped} modules (dense={st['dense']}, "
              f"nn.Linear-expert={st['expert']}, shared_adapters={st['shared']}, "
              f"fused-expert-blocks={st['fused']}, moe_mode={cfg.moe_expert_mode}, rank={cfg.rank})")

    if teacher is not None and cfg.apiq_init:
        ninit = _apiq_init(student, teacher, cfg)
        if verbose:
            print(f"[distill] ApiQ init: {ninit} layers from error-SVD")

    params = _lora_params(student)
    if verbose:
        print(f"[distill] trainable LoRA params: {sum(p.numel() for p in params):,}")

    teacher_logits = None
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        cache = []
        old_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "right"
        with torch.no_grad():
            for text in corpus:
                ids = tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=cfg.max_seq_length)["input_ids"]
                if ids.numel() < 2:
                    cache.append(None); continue
                out = teacher(input_ids=ids.to(next(teacher.parameters()).device))
                cache.append(out.logits.detach().to(dev))
                del out
        tokenizer.padding_side = old_side
        teacher_logits = cache
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if verbose:
            print(f"[distill] cached {sum(x is not None for x in cache)} teacher logits; teacher freed")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    corpus_ids = []
    for text in corpus:
        ids = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=cfg.max_seq_length)["input_ids"][0]
        corpus_ids.append(ids if ids.numel() >= 2 else None)

    student.train()
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.num_steps, eta_min=cfg.learning_rate * 0.1)
    opt.zero_grad()
    ema = 0.0
    B = max(1, cfg.batch_size); N = len(corpus_ids); T = cfg.temperature
    for step in range(cfg.num_steps):
        items = [(i, corpus_ids[i]) for i in ((step * B + j) % N for j in range(B))
                 if corpus_ids[i] is not None]
        if not items:
            continue
        bs = len(items); maxlen = max(x.size(0) for _, x in items)
        
        input_ids = torch.full((bs, maxlen), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((bs, maxlen), dtype=torch.long, device=dev)
        labels = torch.full((bs, maxlen), -100, dtype=torch.long, device=dev)
        for j, (_, x) in enumerate(items):
            n = x.size(0)
            input_ids[j, :n] = x.to(dev); attn[j, :n] = 1; labels[j, :n] = x.to(dev)
        out = student(input_ids=input_ids, attention_mask=attn, labels=labels)
        ce = out.loss
        kd = torch.zeros((), device=dev)
        if teacher_logits is not None:
            ksum = torch.zeros((), device=dev); kn = 0
            for j, (i, x) in enumerate(items):
                tl = teacher_logits[i]
                if tl is None:
                    continue
                L = min(x.size(0), tl.shape[1])
                ksum = ksum + F.kl_div(
                    F.log_softmax(out.logits[j:j+1, :L] / T, -1),
                    F.softmax(tl[:, :L] / T, -1),
                    reduction="batchmean") * (T * T)
                kn += 1
            if kn:
                kd = ksum / kn
        beta = cfg.distill_weight if teacher_logits is not None else 0.0
        loss = ((1 - beta) * ce + beta * kd) / cfg.grad_accum
        loss.backward()
        del out
        if (step + 1) % cfg.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step(); sched.step(); opt.zero_grad()
        ema = 0.95 * ema + 0.05 * loss.item()
        if verbose and (step == 0 or (step + 1) % cfg.log_every == 0):
            print(f"[distill] step {step+1}/{cfg.num_steps} (bs={B}) loss={ema:.4f} "
                  f"ce={ce.item():.4f} kd={float(kd):.4f} lr={sched.get_last_lr()[0]:.2e}")
    student.eval()
    if verbose:
        print(f"[distill] done (batch_size={B}).")
    return student

@torch.no_grad()
def merge_and_requantize(model: nn.Module, K: int, group: int = 256) -> nn.Module:
    from .reconstruct import quantize_matrix_k
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, ExpertLoRALinear):
            s = mod.shared
            w_dense = (mod.base.weight.data.float()
                       + s.scaling * (s.lora_B.data.float() @ s.lora_A.data.float()))
        elif isinstance(mod, LoRALinear):
            w_dense = (mod.base.weight.data.float()
                       + mod.scaling * (mod.lora_B.data.float() @ mod.lora_A.data.float()))
        else:
            continue
        kp = quantize_matrix_k(w_dense, K, group=group, row_chunk=65536)
        new = nn.Linear(mod.base.in_features, mod.base.out_features,
                        bias=mod.base.bias is not None,
                        dtype=mod.base.weight.dtype, device=mod.base.weight.device)
        new.weight.data.copy_(kp.dequantize(dtype=mod.base.weight.dtype))
        new.weight.requires_grad = False
        if mod.base.bias is not None:
            new.bias.data.copy_(mod.base.bias.data)
        parent = model if "." not in name else model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[-1], new)
        n += 1
    if n:
        print(f"[distill] merged + re-ternarized {n} layers at K={K}")
    return model
