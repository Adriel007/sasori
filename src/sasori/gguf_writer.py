from __future__ import annotations

import os

import numpy as np

from .ggml_types import BY_KG, BY_KGA, BY_KGF, TQ2P, TQ3P, TritType
from .pack import QK_SUPER, bytes_per_block_k, bytes_per_block_q4k6, pack_kplane, pack_q4k6
from .reconstruct import DualPlane, KPlane

__all__ = [
    "TQ2P_TYPE_ID", "TQ3P_TYPE_ID", "register_tqkp", "register_tq2p", "register_tq3p",
    "register_tqkp_q4k6", "register_tqkp_asym", "dualplane_to_tq2p_bytes", "kplane_to_tqkp_bytes",
    "kplane_to_q4k6_bytes", "write_gguf", "write_lora_adapter_gguf", "lr_bpw",
]

TQ2P_TYPE_ID = TQ2P.ggml_id
TQ3P_TYPE_ID = TQ3P.ggml_id

def _register(t: TritType):
    import aenum
    import gguf
    from gguf.constants import GGML_QUANT_SIZES

    if not hasattr(gguf.GGMLQuantizationType, t.name):
        aenum.extend_enum(gguf.GGMLQuantizationType, t.name, t.ggml_id)
    member = getattr(gguf.GGMLQuantizationType, t.name)
    GGML_QUANT_SIZES[member] = (t.qk, t.block_bytes())     
    return member

def register_tqkp(k: int, g: int = 256):
    if (k, g) not in BY_KG:
        raise ValueError(f"no ggml type for (K={k}, g={g}); known: {sorted(BY_KG)}")
    return _register(BY_KG[(k, g)])

def register_tq2p(g: int = 256):
    return register_tqkp(2, g)

def register_tq3p(g: int = 256):
    return register_tqkp(3, g)

def register_all_tqkp():
    from .ggml_types import ALL
    for t in ALL:
        _register(t)

def register_tqkp_q4k6(k: int, g: int = 32):
    key = (k, g, "q4k6")
    if key not in BY_KGF:
        raise ValueError(f"no q4k6 ggml type for (K={k}, g={g}); known: "
                         f"{sorted(kk for kk in BY_KGF if kk[2] == 'q4k6')}")
    return _register(BY_KGF[key])

def register_tqkp_asym(k: int = 1, g: int = 256):
    if (k, g) not in BY_KGA:
        raise ValueError(f"no asymmetric ggml type for (K={k}, g={g}); known: {sorted(BY_KGA)}")
    return _register(BY_KGA[(k, g)])

def kplane_to_tqkp_bytes(kp: KPlane) -> np.ndarray:
    out, inn = kp.shape
    raw = np.frombuffer(pack_kplane(kp), dtype=np.uint8)
    return raw.reshape(out, (inn // QK_SUPER) * bytes_per_block_k(QK_SUPER, kp.K, kp.group, asym=kp.has_offsets))

def kplane_to_q4k6_bytes(kp: KPlane) -> np.ndarray:
    out, inn = kp.shape
    raw = np.frombuffer(pack_q4k6(kp), dtype=np.uint8)
    return raw.reshape(out, (inn // QK_SUPER) * bytes_per_block_q4k6(QK_SUPER, kp.K, kp.group))

def dualplane_to_tq2p_bytes(dp: DualPlane) -> np.ndarray:
    return kplane_to_tqkp_bytes(KPlane.from_dualplane(dp))

def _lora_to_f16(x) -> np.ndarray:
    if hasattr(x, "detach"):                                 
        x = x.detach().cpu().float().numpy()
    return np.ascontiguousarray(np.asarray(x), dtype=np.float16)

def lr_bpw(adapters: dict) -> float:
    add_bits = base_params = 0
    for U, Vrow in adapters.values():
        out, r = int(U.shape[0]), int(U.shape[1])
        inn = int(Vrow.shape[1])
        add_bits += 16 * r * (out + inn)
        base_params += out * inn
    return add_bits / base_params if base_params else 0.0

def write_lora_adapter_gguf(adapters: dict, out_path: str | os.PathLike, arch: str = "llama",
                            alpha: float | None = None) -> str:
    import gguf

    if not adapters:
        raise ValueError("write_lora_adapter_gguf: `adapters` is empty")
    prepared: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ranks: set[int] = set()
    for name, uv in adapters.items():
        U, Vrow = uv
        U = _lora_to_f16(U)                                   
        Vrow = _lora_to_f16(Vrow)                             
        if U.ndim != 2 or Vrow.ndim != 2:
            raise ValueError(f"{name}: U and Vrow must be 2-D, got {U.shape} and {Vrow.shape}")
        if U.shape[1] != Vrow.shape[0]:
            raise ValueError(f"{name}: rank mismatch — U[out,r]={U.shape} vs Vrow[r,in]={Vrow.shape} "
                             f"(U.shape[1] must equal Vrow.shape[0])")
        ranks.add(U.shape[1])
        prepared[name] = (U, Vrow)
    if alpha is None:
        if len(ranks) != 1:
            raise ValueError("write_lora_adapter_gguf: adapters have mixed ranks "
                             f"{sorted(ranks)}; a single adapter.lora.alpha can only give scale=1 for a "
                             "uniform rank. Pass alpha explicitly, or pad U,V to a common rank.")
        alpha = float(next(iter(ranks)))

    w = gguf.GGUFWriter(str(out_path), arch)
    w.add_type(gguf.GGUFType.ADAPTER)                         
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")             
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))  
    for name, (U, Vrow) in prepared.items():
        w.add_tensor(name + ".lora_a", Vrow)                 
        w.add_tensor(name + ".lora_b", U)                    
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(out_path)

def write_gguf(path: str | os.PathLike, arch: str, tensors: dict, metadata: dict | None = None,
               scale_fmt: str = "f16") -> str:
    import gguf

    if scale_fmt not in ("f16", "q4k6"):
        raise ValueError(f"scale_fmt must be 'f16' or 'q4k6', got {scale_fmt!r}")
    reg: dict[tuple, object] = {}
    w = gguf.GGUFWriter(str(path), arch)
    for k, v in (metadata or {}).items():
        if isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        else:
            raise TypeError(f"unsupported metadata type for {k!r}: {type(v)}")
    for name, t in tensors.items():
        if isinstance(t, DualPlane):
            t = KPlane.from_dualplane(t)
        if isinstance(t, KPlane):
            if scale_fmt == "q4k6":
                key = (t.K, t.group)
                if key not in reg:
                    reg[key] = register_tqkp_q4k6(*key)
                w.add_tensor(name, kplane_to_q4k6_bytes(t), raw_dtype=reg[key])   
            elif t.has_offsets:                          
                key = ("asym", t.K, t.group)
                if key not in reg:
                    reg[key] = register_tqkp_asym(t.K, t.group)
                w.add_tensor(name, kplane_to_tqkp_bytes(t), raw_dtype=reg[key])
            else:
                key = (t.K, t.group)
                if key not in reg:
                    reg[key] = register_tqkp(*key)
                w.add_tensor(name, kplane_to_tqkp_bytes(t), raw_dtype=reg[key])
        else:
            w.add_tensor(name, np.asarray(t))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)
