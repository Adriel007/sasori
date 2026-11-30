import os, sys, json, time, itertools

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.environ.get("POC_ROOT", os.path.abspath(os.path.join(_HERE, "..", "..")))
sys.path[:0] = [os.path.join(_ROOT, "sasori", "scripts"), os.path.join(_ROOT, "sasori", "src")]

import torch
from sasori.reconstruct import quantize_matrix_k, _joint_k_rows  
from sasori.rotate import _is_pow2, _hadamard_pow2, _random_ortho  
from bench_provenance import dump_bench, BACKEND_FAKEQUANT       

_CALIB_MAXLEN = int(os.environ.get("RD8_CALIB_MAXLEN", "512"))   

_TRIT = (-1.0, 0.0, 1.0)

def _cands(K, device, dtype):
    return torch.tensor(list(itertools.product(_TRIT, repeat=K)), device=device, dtype=dtype)  

@torch.no_grad()
def _argmin_col(target, scales_c, cands):
    vals = cands @ scales_c.t()                                  
    err = (target.unsqueeze(0) - vals).pow_(2)                   
    best = err.argmin(dim=0)                                     
    ar = torch.arange(target.shape[0], device=target.device)
    return cands[best], vals[best, ar]                           

@torch.no_grad()
def gptq_ternary_kplane(W, H, K, group, percdamp=0.01, actorder=False, diagH=False):
    dev = W.device
    W = W.float()
    out, inn = W.shape
    g = group if (group > 0 and inn % group == 0) else inn
    
    kp = quantize_matrix_k(W, K, group=g)
    scales = [s.to(dev).float().clone() for s in kp.scales]      
    cands = _cands(K, dev, W.dtype)                              
    codes = [torch.zeros(out, inn, dtype=torch.int8, device=dev) for _ in range(K)]
    Wh = torch.zeros(out, inn, device=dev)

    
    
    order = torch.arange(inn, device=dev)
    if actorder and not diagH:
        order = torch.argsort(torch.diagonal(H).to(torch.float64), descending=True)

    Hinv = None
    if not diagH:

        Hd = H.to(torch.float64).clone()
        if actorder:
            Hd = Hd[order][:, order]                             
        d0 = torch.diagonal(Hd)
        dead = d0 == 0
        if dead.any():
            Hd[dead, dead] = 1.0                                 
        damp = percdamp * torch.mean(torch.diagonal(Hd))
        di = torch.arange(inn, device=dev)
        Hd[di, di] += damp

        
        try:
            L = torch.linalg.cholesky(Hd)
        except torch.linalg.LinAlgError:
            Hd = 0.5 * (Hd + Hd.transpose(0, 1))
            for _ in range(6):
                damp = damp * 10
                Hd[di, di] += damp
                try:
                    L = torch.linalg.cholesky(Hd)
                    print(f"[rd2] cholesky retry OK (damp escalado p/ {float(damp):.3e})", flush=True)
                    break
                except torch.linalg.LinAlgError:
                    continue
            else:
                raise
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True).to(W.dtype)   

    Wwork = W.clone()                                            
    for j in range(inn):
        c = int(order[j])                                        
        gi = c // g                                              
        scales_c = torch.stack([scales[k][:, gi] for k in range(K)], dim=1)   
        code_c, deq_c = _argmin_col(Wwork[:, c], scales_c, cands)
        Wh[:, c] = deq_c
        for k in range(K):
            codes[k][:, c] = code_c[:, k].to(torch.int8)
        if not diagH:
            d = Hinv[j, j]
            err = (Wwork[:, c] - deq_c) / d                      
            future = order[j + 1:]                               
            if future.numel():                                   
                Wwork[:, future] -= torch.outer(err, Hinv[j, j + 1:])
    return Wh, codes, [s.clone() for s in scales]

@torch.no_grad()
def _batched_hinv(H, percdamp, dev, out_dtype):
    Hd = H.to(torch.float64).clone()                              
    B, inn, _ = Hd.shape
    diagv = torch.diagonal(Hd, dim1=-2, dim2=-1)                  
    dead = diagv == 0
    if dead.any():
        diagv[dead] = 1.0                                        
    damp = percdamp * diagv.mean(dim=1)                          
    diagv += damp.unsqueeze(1)                                   
    L, info = torch.linalg.cholesky_ex(Hd)
    if (info != 0).any():
        di = torch.arange(inn, device=dev)
        for b in torch.nonzero(info != 0, as_tuple=False).flatten().tolist():
            Hb = 0.5 * (Hd[b] + Hd[b].transpose(0, 1))
            dmp = damp[b].clone()
            for _ in range(6):
                dmp = dmp * 10
                Hb[di, di] += dmp
                try:
                    L[b] = torch.linalg.cholesky(Hb)
                    print(f"[rd2] cholesky(batch) retry OK b={b} (damp -> {float(dmp):.3e})", flush=True)
                    break
                except torch.linalg.LinAlgError:
                    continue
            else:
                raise torch.linalg.LinAlgError(f"cholesky falhou apos retry no expert batch b={b}")
    Hinv = torch.cholesky_inverse(L)                             
    Hinv = torch.linalg.cholesky(Hinv, upper=True).to(out_dtype)
    return Hinv

@torch.no_grad()
def gptq_ternary_kplane_batched(W, H, K, group, percdamp=0.01):
    dev = W.device
    W = W.float()
    B, out, inn = W.shape
    g = group if (group > 0 and inn % group == 0) else inn
    ng = inn // g

    Ts, As = _joint_k_rows(W.reshape(B * out * ng, g), K, niter=25, lam=1e-2, tol=0.0)
    scales = [As[k].reshape(B, out, ng).to(dev).float() for k in range(K)]     
    cands = _cands(K, dev, W.dtype)                                            
    Hinv = _batched_hinv(H.to(dev), percdamp, dev, W.dtype)                    

    codes = [torch.zeros(B, out, inn, dtype=torch.int8, device=dev) for _ in range(K)]
    Wh = torch.zeros(B, out, inn, device=dev)
    Wwork = W.clone()
    for c in range(inn):
        gi = c // g
        scales_c = torch.stack([scales[k][:, :, gi] for k in range(K)], dim=2)  

        vals = torch.matmul(cands, scales_c.transpose(1, 2))                    
        target = Wwork[:, :, c]                                                 
        best = (target.unsqueeze(1) - vals).pow_(2).argmin(dim=1)               
        deq_c = vals.gather(1, best.unsqueeze(1)).squeeze(1)                    
        Wh[:, :, c] = deq_c
        code_c = cands[best]                                                    
        for k in range(K):
            codes[k][:, :, c] = code_c[:, :, k].to(torch.int8)
        d = Hinv[:, c, c]                                                       
        err = (target - deq_c) / d.unsqueeze(1)                                 
        if c + 1 < inn:                                                         
            Wwork[:, :, c + 1:] -= err.unsqueeze(2) * Hinv[:, c, c + 1:].unsqueeze(1)
    return Wh, codes, scales

def _fold_rotation(inn, seed, dev, dtype):
    gen = torch.Generator(device=dev).manual_seed((int(seed) & 0xFFFF) * 100069 + int(inn))
    if _is_pow2(inn):
        H = _hadamard_pow2(inn, dev, dtype)
        signs = torch.randint(0, 2, (inn,), generator=gen, device=dev).to(dtype) * 2 - 1
        return H * signs.unsqueeze(0)                    

    
    
    if os.environ.get("RD10_DEPLOY_ROT", "0") == "1":
        from sasori.rotate import hadamard_kron
        R, _ = hadamard_kron(inn, seed, dev, torch.float64)
        return R.to(dtype)

    
    A = torch.randn(inn, inn, generator=gen, device=dev, dtype=torch.float64)
    Q, Rq = torch.linalg.qr(A)
    s = torch.sign(torch.diagonal(Rq))
    s = torch.where(s == 0, torch.ones_like(s), s)
    return (Q * s.unsqueeze(0)).to(dtype)

@torch.no_grad()
def _batched_datafree_quant(W, K, group):
    B, out, inn = W.shape
    g = group if (group > 0 and inn % group == 0) else inn
    ng = inn // g
    Ts, As = _joint_k_rows(W.reshape(B * out * ng, g).float(), K, niter=25, lam=1e-2, tol=0.0)
    Wh = sum(As[k].unsqueeze(1) * Ts[k] for k in range(K))       
    return Wh.reshape(B, out, inn).to(W.dtype)

@torch.no_grad()
def gptq_ternary_kplane_foldlocal(W, H_hess, K, group, seed, percdamp=0.01, ef=True):
    R = _fold_rotation(W.shape[1], seed, W.device, W.dtype)
    W_rot = W.float() @ R
    if ef:
        if H_hess is None:
            raise RuntimeError("fold-local EF pediu H_hess mas veio None (coleta de H nao cobriu a camada)")
        H_rot = R.t() @ H_hess.to(W.device, torch.float32) @ R
        Wh_rot, _, _ = gptq_ternary_kplane(W_rot, H_rot, K, group, percdamp=percdamp)
    else:
        Wh_rot = quantize_matrix_k(W_rot, K, group=group).dequantize(torch.float32)
    return (Wh_rot @ R.t()).to(W.dtype)

@torch.no_grad()
def gptq_ternary_kplane_batched_foldlocal(W, H_hess, K, group, seed, percdamp=0.01, ef=True, deploy=False):
    dev = W.device
    inn = W.shape[-1]
    if deploy:
        from sasori.rotate import hadamard_kron
        R, _ = hadamard_kron(inn, seed, dev, torch.float32)       
    else:
        R = _fold_rotation(inn, seed, dev, torch.float32)         
    W_rot = torch.matmul(W.float(), R)                            
    if ef:
        if H_hess is None:
            raise RuntimeError("fold-local batched EF pediu H_hess mas veio None")
        H_rot = torch.matmul(torch.matmul(R.t(), H_hess.to(dev, torch.float32)), R)   
        Wh_rot, _, _ = gptq_ternary_kplane_batched(W_rot, H_rot, K, group, percdamp=percdamp)
    else:
        Wh_rot = _batched_datafree_quant(W_rot, K, group)         
    if deploy:
        return Wh_rot.to(W.dtype)                                 
    return torch.matmul(Wh_rot, R.t()).to(W.dtype)                

def _werr(W, Wh, X):
    return ((W - Wh) @ X).pow(2).sum().item()                   

def _ferr(W, Wh):
    return (W - Wh).pow(2).sum().item()                         

def _make_X_aniso(inn, T, n_spike, spike_var, gen, dev):
    Z = torch.randn(inn, T, generator=gen, device=dev)
    Q, _ = torch.linalg.qr(torch.randn(inn, inn, generator=gen, device=dev))
    d = torch.ones(inn, device=dev)
    idx = torch.randperm(inn, generator=gen, device=dev)[:n_spike]
    d[idx] = spike_var ** 0.5
    return Q @ (d.unsqueeze(1) * Z)

def run_gate():
    torch.manual_seed(0)
    dev = "cpu"
    gen = torch.Generator(device=dev).manual_seed(0)

    N, T_a, T_i = 512, 2048, 65536
    GROUP, N_SPIKE, SPIKE_VAR = 128, 8, 25.0
    W = torch.randn(N, N, generator=gen, device=dev)
    X_a = _make_X_aniso(N, T_a, N_SPIKE, SPIKE_VAR, gen, dev)     
    X_i = torch.randn(N, T_i, generator=gen, device=dev)         
    H_a, H_i = X_a @ X_a.t(), X_i @ X_i.t()
    cond_a = torch.linalg.eigvalsh(H_a); cond_a = (cond_a[-1] / cond_a[0].clamp(min=1e-9)).item()
    cond_i = torch.linalg.eigvalsh(H_i); cond_i = (cond_i[-1] / cond_i[0].clamp(min=1e-9)).item()
    print(f"[gate] W={list(W.shape)} group={GROUP} | H_aniso cond={cond_a:.1f} (spike {SPIKE_VAR:.0f}x, "
          f"{N_SPIKE} dirs) | H_iso cond={cond_i:.2f}\n", flush=True)

    print(f"{'K':>2} {'H':>5} {'method':>10} {'wErr=||(W-Wh)X||^2':>20} {'fErr=||W-Wh||^2':>17} {'wErr/frob':>10}")
    print("-" * 72)
    ok = True
    summary = {}
    for K in (2, 3):
        Wh_frob = quantize_matrix_k(W, K, group=GROUP).dequantize()   
        
        Wh_dg, cod_dg, _ = gptq_ternary_kplane(W, H_a, K, GROUP, diagH=True)
        match_dg = (Wh_dg - Wh_frob).abs().le(1e-4).float().mean().item()
        assert match_dg >= 0.999, f"diagH != frobenius (match {match_dg:.4f}) -> reducao data-free quebrou"
        
        Wh_I, _, _ = gptq_ternary_kplane(W, torch.eye(N, device=dev), K, GROUP, diagH=False)
        match_I = (Wh_I - Wh_frob).abs().le(1e-4).float().mean().item()
        assert match_I >= 0.999, f"fullH@(H=I) != frobenius (match {match_I:.4f}) -> FREE LUNCH / impl infiel"
        
        Wh_f, cod_f, sca_f = gptq_ternary_kplane(W, H_a, K, GROUP, diagH=False)
        recon = sum(sca_f[k].repeat_interleave(GROUP, dim=1) * cod_f[k].float() for k in range(K))
        assert (Wh_f - recon).abs().max().item() < 1e-4, "Wh != recon(codes,scales)"

        rows = {}
        for hkind, H, X in (("aniso", H_a, X_a), ("iso", H_i, X_i)):
            we_frob, fe_frob = _werr(W, Wh_frob, X), _ferr(W, Wh_frob)
            Wh_full, _, _ = gptq_ternary_kplane(W, H, K, GROUP, diagH=False)
            Wh_diag, _, _ = gptq_ternary_kplane(W, H, K, GROUP, diagH=True)
            we_full, fe_full = _werr(W, Wh_full, X), _ferr(W, Wh_full)
            we_diag = _werr(W, Wh_diag, X)
            rows[hkind] = {"frob": we_frob, "full": we_full, "diag": we_diag}
            for name, we, fe in (("frobenius", we_frob, fe_frob), ("diagH-EF", we_diag, _ferr(W, Wh_diag)),
                                 ("fullH-EF", we_full, fe_full)):
                print(f"{K:>2} {hkind:>5} {name:>10} {we:>20.4f} {fe:>17.4f} {we/we_frob:>10.4f}")
        print("-" * 72)
        imp_a = 1.0 - rows["aniso"]["full"] / rows["aniso"]["frob"]      
        dif_i = abs(1.0 - rows["iso"]["full"] / rows["iso"]["frob"])     
        k_pass = (imp_a > 0.005) and (dif_i < 0.02) and (imp_a > 3 * dif_i)
        ok = ok and k_pass
        summary[f"K{K}"] = {"aniso_rel_improve": round(imp_a, 4), "iso_rel_absdiff": round(dif_i, 4),
                            "wErr_aniso_frob": round(rows["aniso"]["frob"], 2),
                            "wErr_aniso_fullH": round(rows["aniso"]["full"], 2),
                            "wErr_iso_frob": round(rows["iso"]["frob"], 2),
                            "wErr_iso_fullH": round(rows["iso"]["full"], 2), "pass": k_pass}
        print(f"[gate] K{K}: aniso fullH melhora {imp_a*100:+.2f}% vs frobenius | iso |desvio| "
              f"{dif_i*100:.2f}% | K{K} {'PASS' if k_pass else 'FAIL'}\n", flush=True)

    print("=" * 72)
    print(f"[gate] VERDICT: {'PASS' if ok else 'FAIL'} — "
          + ("error-feedback fullH baixa o erro-ponderado sob anisotropia e ~=frobenius sob isotropia "
             "(mecanismo fiel; vale rodar no pod)." if ok else
             "mecanismo/impl NAO passou -> PULAR o pod (a variante data-aware nao entrega no sintetico)."))
    print("[gate] summary:", json.dumps(summary))
    return ok

def _collect_H(model, tok, corpus, ncalib, name_prefix=None):
    import torch.nn as nn
    import exp_moe_distill
    _SKIP, _ROUTER = exp_moe_distill._SKIP_QUANT, exp_moe_distill._ROUTER_LEAVES
    Hs, hooks = {}, []
    h_cpu = os.environ.get("RD8_H_CPU", "0") == "1"    
    _hb = os.environ.get("RD10_H_HEARTBEAT", "0") == "1"   
    _hbst = {"fire": 0, "first_seq": True, "t0": None}     

    def mk(name):
        def hook(_m, inp):
            x = inp[0]

            
            if _hb and _hbst["first_seq"]:                       
                _hbst["fire"] += 1
                if _hbst["fire"] % 8 == 0:
                    dt = (time.time() - _hbst["t0"]) if _hbst["t0"] else 0.0
                    print(f"[rd2-H] camada#{_hbst['fire']} {name} in={x.shape[-1]} h_cpu={int(h_cpu)} "
                          f"t+{dt:.1f}s", flush=True)
            x = x.reshape(-1, x.shape[-1]).float()               
            g = x.t() @ x
            if h_cpu:
                g = g.cpu()                                      
            if name in Hs:
                Hs[name][0] += g; Hs[name][1] += x.shape[0]
            else:
                Hs[name] = [g, x.shape[0]]
        return hook

    targets = [(name, mod) for name, mod in model.named_modules()
               if isinstance(mod, nn.Linear)
               and name.rsplit(".", 1)[-1] not in _SKIP and name.rsplit(".", 1)[-1] not in _ROUTER
               and min(mod.weight.shape) >= 64
               and (name_prefix is None or name.startswith(name_prefix))]

    
    nchunks = max(1, int(os.environ.get("RD2_HCHUNKS", "1")))
    dev = next(model.parameters()).device

    
    
    hb = os.environ.get("RD10_H_HEARTBEAT", "0") == "1"
    hb_every = max(1, int(os.environ.get("RD10_H_HEARTBEAT_EVERY", "16")))
    maxpos = int(getattr(getattr(model, "config", None), "max_position_embeddings", 0) or 0)
    model.eval()
    out = {}
    for ci in range(nchunks):
        chunk = targets[ci::nchunks]
        if not chunk:
            continue
        Hs.clear(); hooks.clear()
        for name, mod in chunk:
            hooks.append(mod.register_forward_pre_hook(mk(name)))
        t_chunk = time.time()
        maxlen_seen = 0
        _hbst["t0"] = t_chunk; _hbst["fire"] = 0                 
        with torch.no_grad():
            for si, text in enumerate(corpus[:ncalib]):
                _hbst["first_seq"] = (si == 0)                   

                

                ids = tok(text, return_tensors="pt", truncation=True,
                          max_length=_CALIB_MAXLEN).input_ids.to(dev)
                if hb:
                    maxlen_seen = max(maxlen_seen, ids.shape[1])
                    if si < 3 or (si + 1) % hb_every == 0:
                        warn = " >max_pos!" if (maxpos and ids.shape[1] > maxpos) else ""
                        print(f"[rd2-H] chunk {ci+1}/{nchunks} seq {si+1}/{min(ncalib,len(corpus))} "
                              f"ids.shape={list(ids.shape)}{warn} elapsed={time.time()-t_chunk:.1f}s", flush=True)
                model(ids)
        for h in hooks:
            h.remove()
        for n, (Hacc, cnt) in Hs.items():
            out[n] = (Hacc / max(cnt, 1)).cpu()                  
        if nchunks > 1 or hb:
            _hbextra = f" maxlen={maxlen_seen} em {time.time()-t_chunk:.1f}s" if hb else ""
            print(f"[rd2] H chunk {ci+1}/{nchunks} ({len(chunk)} camadas) coletada{_hbextra}", flush=True)
        torch.cuda.empty_cache()
    return out

@torch.no_grad()
def _quantize_model_(model, K, group, method, Hs):
    import torch.nn as nn
    import exp_moe_distill
    _SKIP, _ROUTER, _EXPERT = (exp_moe_distill._SKIP_QUANT, exp_moe_distill._ROUTER_LEAVES,
                               exp_moe_distill._EXPERT_LEAVES)
    st = {"linear": 0, "ef": 0, "frob": 0, "expert_mats": 0, "no_H": 0}
    dev = next(model.parameters()).device
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if not (isinstance(mod, nn.Linear) and leaf not in _SKIP and leaf not in _ROUTER
                and min(mod.weight.shape) >= 64):
            continue
        W = mod.weight.data
        if method == "frobenius" or name not in Hs:
            if method != "frobenius":
                st["no_H"] += 1
            Wh = quantize_matrix_k(W.float(), K, group=group, row_chunk=65536).dequantize(W.dtype)
            st["frob"] += 1
        else:
            H = Hs[name].to(dev)
            Wh, _, _ = gptq_ternary_kplane(W.float(), H, K, group, diagH=(method == "diagH"))
            del H; st["ef"] += 1
        mod.weight.data.copy_(Wh.to(W.dtype))
        st["linear"] += 1
    
    for name, p in model.named_parameters():
        if p.dim() == 3 and "experts" in name and name.split(".")[-1] in _EXPERT:
            for e in range(p.shape[0]):
                p.data[e] = quantize_matrix_k(p.data[e].float(), K, group=group,
                                              row_chunk=65536).dequantize(p.dtype)
                st["expert_mats"] += 1
    return st

def run_eval():
    import gc
    import exp_frontier
    from exp_frontier import load_fp, evalmulti, build_corpus
    t0 = time.time()
    exp_frontier.MODEL = os.environ.get("RD2_MODEL", "Qwen/Qwen2.5-1.5B")
    exp_frontier.TASKS = ["gsm8k"]
    _lim = int(os.environ.get("RD2_LIMIT", "200"))
    exp_frontier.LIMIT = None if _lim == 0 else _lim
    K = int(os.environ.get("RD2_K", "3"))
    GROUP = int(os.environ.get("RD2_GROUP", "256"))
    NCALIB = int(os.environ.get("RD2_NCALIB", "512"))
    METHODS = [m.strip() for m in os.environ.get("RD2_METHODS", "frobenius,diagH,fullH").split(",") if m.strip()]
    R = {"_meta": {"experiment": "RD2/Ataque2 GPTQ error-feedback nos trits (data-aware)",
                   "model": exp_frontier.MODEL, "K": K, "group": GROUP, "limit": exp_frontier.LIMIT,
                   "ncalib": NCALIB, "methods": METHODS,
                   "eval": "official lm-eval, gsm8k flexible-extract, no chat template",
                   "note": "H=avg x^T x (por-token) por Linear via hooks; error-feedback GPTQ; "
                           "frobenius=data-free (teto/piso K-PTQ); diagH=controle NO-GO"}}

    m, tok = load_fp()
    R["FP"] = evalmulti(m, tok); print("[rd2] FP", R["FP"], flush=True)
    corpus = build_corpus(tok, max(NCALIB, 128))
    print(f"[rd2] coletando H em {NCALIB} seqs de calibracao ...", flush=True)
    Hs = _collect_H(m, tok, corpus, NCALIB)
    print(f"[rd2] H coletada p/ {len(Hs)} Linears", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()

    for method in METHODS:
        m, _ = load_fp()
        nq = _quantize_model_(m, K, GROUP, method, Hs)
        res = evalmulti(m, tok)
        R[method] = {**res, "quant": nq}
        print(f"[rd2] {method}", R[method], flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()

    fp = R["FP"].get("gsm8k")
    R["summary"] = {"FP_gsm8k": fp, "K_PTQ_ceiling": "frobenius",
                    "gsm8k": {mth: R[mth].get("gsm8k") for mth in METHODS},
                    "retention": {mth: (round(R[mth].get("gsm8k") / fp, 4)
                                        if (R[mth].get("gsm8k") is not None and fp) else None)
                                  for mth in METHODS}}
    R["_meta"]["minutes"] = round((time.time() - t0) / 60, 1)
    tag = os.environ.get("DS_OUT_TAG", exp_frontier.MODEL.split("/")[-1].replace(".", "p"))
    out = os.path.join(_ROOT, "sasori", "bench", f"rd2_gptqef_{tag}.json")
    out = dump_bench(out, R, backend=BACKEND_FAKEQUANT)
    print("[rd2] DONE", json.dumps(R["summary"]), "->", out, flush=True)

def _foldtest():
    
    for inn in (256, 768):
        R = _fold_rotation(inn, seed=0, dev="cpu", dtype=torch.float64)
        off = (R @ R.t() - torch.eye(inn, dtype=torch.float64)).abs().max().item()
        assert off < 1e-9, f"R nao-ortonormal in={inn}: max|RR^T-I|={off:.2e}"
        assert torch.equal(R, _fold_rotation(inn, 0, "cpu", torch.float64)), f"R nao-deterministica in={inn}"
        print(f"[foldtest] R ortonormal in={inn} ({'Hadamard' if _is_pow2(inn) else 'ortho'}) "
              f"max|RR^T-I|={off:.1e} OK")

    out, inn, group = 40, 256, 64
    torch.manual_seed(0)
    W = torch.randn(out, inn, dtype=torch.float64)
    
    R = _fold_rotation(inn, 0, "cpu", torch.float64)
    err = ((W @ R) @ R.t() - W).abs().max().item()
    assert err < 1e-9, f"fold Q=I nao reconstroi W: max={err:.2e}"
    print(f"[foldtest] bit-exact Q=identidade (W.R).R^T==W max={err:.1e} OK")

    Wf = W.float()
    Hh = torch.diag(torch.rand(inn) + 0.1)                       
    Wh_fold = gptq_ternary_kplane_foldlocal(Wf, Hh, K=1, group=group, seed=0, ef=True)   
    Rf = _fold_rotation(inn, 0, "cpu", torch.float32)
    x = torch.randn(inn, 8)
    online = (Wh_fold @ Rf) @ (Rf.t() @ x)                       
    folded = Wh_fold @ x                                         
    d = (online - folded).abs().max().item()
    assert d < 1e-3, f"fold-vs-online divergiu: max={d:.2e}"
    print(f"[foldtest] equivalencia fold-vs-online max|dif|={d:.1e} OK")

    B = 3
    Wb = torch.randn(B, out, inn)
    Hb = torch.stack([torch.diag(torch.rand(inn) + 0.1) for _ in range(B)])
    Wh_b = gptq_ternary_kplane_batched_foldlocal(Wb, Hb, K=1, group=group, seed=1, ef=True)
    for b in range(B):
        Wh_u = gptq_ternary_kplane_foldlocal(Wb[b], Hb[b], K=1, group=group, seed=1, ef=True)
        db = (Wh_b[b] - Wh_u).abs().max().item()
        assert db < 1e-4, f"batched fold != unitario b={b}: max={db:.2e}"
    print("[foldtest] batched fold-local EF == unitario por-slice OK")

    Wh_df = gptq_ternary_kplane_batched_foldlocal(Wb, None, K=1, group=group, seed=1, ef=False)
    Rf1 = _fold_rotation(inn, 1, "cpu", torch.float32)
    for b in range(B):
        Wr = Wb[b].float() @ Rf1
        Wh_ref = quantize_matrix_k(Wr, 1, group=group).dequantize(torch.float32) @ Rf1.t()
        dd = (Wh_df[b] - Wh_ref).abs().max().item()
        assert dd < 1e-4, f"data-free batched != por-matriz b={b}: max={dd:.2e}"
    print("[foldtest] data-free batched fold == quantize_matrix_k por-matriz OK")
    print("[foldtest] OK — fold local (rot input-side, R^T H R, de-rot no peso) validado ($0, sem HF)")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "--gate"
    if mode == "--gate":
        sys.exit(0 if run_gate() else 1)
    elif mode == "--eval":
        run_eval()
    elif mode == "--foldtest":
        _foldtest()
    else:
        print(f"uso: {sys.argv[0]} [--gate | --eval | --foldtest]"); sys.exit(2)
