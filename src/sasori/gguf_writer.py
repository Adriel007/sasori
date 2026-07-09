from __future__ import annotations

import os

import numpy as np

from .ggml_types import BY_KG, TQ2P, TQ3P, TritType
from .pack import QK_SUPER, bytes_per_block_k, pack_kplane
from .reconstruct import DualPlane, KPlane

__all__ = [
    "TQ2P_TYPE_ID", "TQ3P_TYPE_ID", "register_tqkp", "register_tq2p", "register_tq3p",
    "dualplane_to_tq2p_bytes", "kplane_to_tqkp_bytes", "write_gguf",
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

def kplane_to_tqkp_bytes(kp: KPlane) -> np.ndarray:
    out, inn = kp.shape
    raw = np.frombuffer(pack_kplane(kp), dtype=np.uint8)
    return raw.reshape(out, (inn // QK_SUPER) * bytes_per_block_k(QK_SUPER, kp.K, kp.group))

def dualplane_to_tq2p_bytes(dp: DualPlane) -> np.ndarray:
    return kplane_to_tqkp_bytes(KPlane.from_dualplane(dp))

def write_gguf(path: str | os.PathLike, arch: str, tensors: dict, metadata: dict | None = None) -> str:
    import gguf

    reg: dict[tuple[int, int], object] = {}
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
