from __future__ import annotations

import os

import numpy as np

from .ggml_types import BY_K, TQ2P, TQ3P
from .pack import bytes_per_block, bytes_per_block_k, pack_dualplane, pack_kplane
from .reconstruct import DualPlane, KPlane

__all__ = [
    "TQ2P_TYPE_ID", "TQ3P_TYPE_ID", "register_tq2p", "register_tq3p",
    "dualplane_to_tq2p_bytes", "kplane_to_tqkp_bytes", "write_gguf",
]

TQ2P_TYPE_ID = TQ2P.ggml_id
TQ3P_TYPE_ID = TQ3P.ggml_id
_KP_TYPE = {t.K: (t.name, t.ggml_id) for t in BY_K.values()}

def register_tq2p(qk: int = 128, type_id: int = TQ2P_TYPE_ID):
    import aenum
    import gguf
    from gguf.constants import GGML_QUANT_SIZES

    if not hasattr(gguf.GGMLQuantizationType, "TQ2P"):
        aenum.extend_enum(gguf.GGMLQuantizationType, "TQ2P", type_id)
    GGML_QUANT_SIZES[gguf.GGMLQuantizationType.TQ2P] = (qk, bytes_per_block(qk))
    return gguf.GGMLQuantizationType.TQ2P

def register_tqkp(k: int, qk: int = 128):
    if k not in _KP_TYPE:
        raise ValueError(f"no ggml id assigned for K={k}; known: {sorted(_KP_TYPE)}")
    import aenum
    import gguf
    from gguf.constants import GGML_QUANT_SIZES

    name, type_id = _KP_TYPE[k]
    if not hasattr(gguf.GGMLQuantizationType, name):
        aenum.extend_enum(gguf.GGMLQuantizationType, name, type_id)
    member = getattr(gguf.GGMLQuantizationType, name)
    GGML_QUANT_SIZES[member] = (qk, bytes_per_block_k(qk, k))
    return member

def register_tq3p(qk: int = 128):
    return register_tqkp(3, qk)

def kplane_to_tqkp_bytes(kp: KPlane, qk: int = 128) -> np.ndarray:
    if kp.group != qk:
        raise ValueError(f"TQ{kp.K}P is fixed at block size {qk}; got KPlane with group {kp.group}")
    out, inn = kp.shape
    raw = np.frombuffer(pack_kplane(kp), dtype=np.uint8)
    return raw.reshape(out, (inn // qk) * bytes_per_block_k(qk, kp.K))

def dualplane_to_tq2p_bytes(dp: DualPlane, qk: int = 128) -> np.ndarray:
    if dp.group != qk:
        raise ValueError(f"TQ2P is fixed at block size {qk}; got DualPlane with group {dp.group}")
    out, inn = dp.shape
    raw = np.frombuffer(pack_dualplane(dp), dtype=np.uint8)
    return raw.reshape(out, (inn // qk) * bytes_per_block(qk))

def write_gguf(path: str | os.PathLike, arch: str, tensors: dict, qk: int = 128,
               metadata: dict | None = None) -> str:
    import gguf

    tq2p = register_tq2p(qk)
    kp_types: dict[int, object] = {}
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
            w.add_tensor(name, dualplane_to_tq2p_bytes(t, qk), raw_dtype=tq2p)
        elif isinstance(t, KPlane):
            if t.K not in kp_types:
                kp_types[t.K] = register_tqkp(t.K, qk)
            w.add_tensor(name, kplane_to_tqkp_bytes(t, qk), raw_dtype=kp_types[t.K])
        else:
            w.add_tensor(name, np.asarray(t))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)
