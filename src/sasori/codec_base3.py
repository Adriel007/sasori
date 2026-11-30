
from __future__ import annotations

import numpy as np

__all__ = [
    "pack_trits_base3", "unpack_trits_base3",
    "pack_plane_base3", "unpack_plane_base3",
    "TRITS_PER_BASE3_BYTE", "BASE3_BYTES", "TAIL_2BIT_BYTES",
    "CODEC_BYTES_PER_PLANE",
    "ledger_superblock_bytes", "ledger_model_savings",
]

TRITS_PER_BASE3_BYTE = 5    
BASE3_BYTES = 48             
TAIL_2BIT_BYTES = 4          
CODEC_BYTES_PER_PLANE = BASE3_BYTES + TAIL_2BIT_BYTES  

def pack_trits_base3(codes: np.ndarray) -> np.ndarray:
    u = (codes.astype(np.int16) + 1).astype(np.uint8)  
    n = len(u)
    n_bytes = (n + TRITS_PER_BASE3_BYTE - 1) // TRITS_PER_BASE3_BYTE
    packed = np.zeros(n_bytes, dtype=np.uint8)
    for i in range(n_bytes):
        base = i * TRITS_PER_BASE3_BYTE
        v = 0
        
        for j in range(TRITS_PER_BASE3_BYTE):
            idx = base + j
            val = int(u[idx]) if idx < n else 0
            v += val * (3 ** j)
        packed[i] = v & 0xFF
    return packed

def unpack_trits_base3(packed: np.ndarray, n: int) -> np.ndarray:
    u = np.zeros(n, dtype=np.uint8)
    n_bytes = len(packed)
    for i in range(n_bytes):
        v = int(packed[i])
        base = i * TRITS_PER_BASE3_BYTE
        for j in range(TRITS_PER_BASE3_BYTE):
            idx = base + j
            if idx < n:
                u[idx] = v % 3
                v //= 3
    return (u.astype(np.int16) - 1).astype(np.int8)

def _pack_trits_2bit_tail(codes: np.ndarray) -> np.ndarray:
    u = (codes.astype(np.int16) + 1).astype(np.uint8)
    if u.size == 0:
        return np.array([], dtype=np.uint8)
    u = u.reshape(-1, 4)
    return (u[:, 0] | (u[:, 1] << 2) | (u[:, 2] << 4) | (u[:, 3] << 6)).astype(np.uint8)

def _unpack_trits_2bit_tail(packed: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.array([], dtype=np.int8)
    u = np.empty((len(packed), 4), dtype=np.uint8)
    b = packed.astype(np.uint8)
    u[:, 0] = b & 0x3
    u[:, 1] = (b >> 2) & 0x3
    u[:, 2] = (b >> 4) & 0x3
    u[:, 3] = (b >> 6) & 0x3
    return (u.reshape(-1)[:n].astype(np.int16) - 1).astype(np.int8)

def pack_plane_base3(codes: np.ndarray) -> np.ndarray:
    n = len(codes)
    if n != 256:
        raise ValueError(f"plane pack requires exactly 256 trits, got {n}")
    u = (codes.astype(np.int16) + 1).astype(np.uint8)
    
    qs = pack_trits_base3(codes[:240].astype(np.int8) if hasattr(codes, 'astype') else np.array(codes[:240]))
    assert len(qs) == 48, f"base-3: expected 48 bytes, got {len(qs)}"
    
    qh = _pack_trits_2bit_tail(codes[240:].astype(np.int8) if hasattr(codes, 'astype') else np.array(codes[240:]))
    assert len(qh) == 4, f"2-bit tail: expected 4 bytes, got {len(qh)}"
    return np.concatenate([qs, qh])

def unpack_plane_base3(packed: np.ndarray) -> np.ndarray:
    if len(packed) != CODEC_BYTES_PER_PLANE:
        raise ValueError(f"plane unpack requires {CODEC_BYTES_PER_PLANE} bytes, got {len(packed)}")
    
    trits_base3 = unpack_trits_base3(packed[:BASE3_BYTES], 240)
    
    trits_tail = _unpack_trits_2bit_tail(packed[BASE3_BYTES:], 16)
    return np.concatenate([trits_base3, trits_tail])

QK_SUPER = 256

def ledger_superblock_bytes(K: int, g: int, scale_fmt: str = "q4k6") -> dict:
    assert QK_SUPER % g == 0, f"group {g} must divide super-block {QK_SUPER}"
    nsub = QK_SUPER // g

    if scale_fmt == "q4k6":
        scale_bytes = K * nsub * 1 + K * 2   
    elif scale_fmt == "f16":
        scale_bytes = K * nsub * 2            
    else:
        raise ValueError(f"unknown scale_fmt: {scale_fmt}")

    current_trit_bytes = K * (QK_SUPER // 4)  
    current_total = current_trit_bytes + scale_bytes
    current_bpw = current_total * 8 / QK_SUPER

    base3_trit_bytes = K * CODEC_BYTES_PER_PLANE  
    base3_total = base3_trit_bytes + scale_bytes
    base3_bpw = base3_total * 8 / QK_SUPER

    delta_abs = current_total - base3_total
    delta_rel = delta_abs / current_total if current_total > 0 else 0.0

    return {
        "g": g, "K": K, "QK": QK_SUPER, "nsub": nsub, "scale_fmt": scale_fmt,
        "current": {"trit_bytes": current_trit_bytes, "scale_bytes": scale_bytes,
                     "total_bytes": current_total, "bpw": round(current_bpw, 4)},
        "base3":   {"trit_bytes": base3_trit_bytes,   "scale_bytes": scale_bytes,
                     "total_bytes": base3_total,   "bpw": round(base3_bpw, 4)},
        "delta":   {"bytes_per_superblock": delta_abs, "rel": round(delta_rel, 6)},
    }

def ledger_model_savings(K: int, g: int, scale_fmt: str = "q4k6",
                          linear_in_features: int = 0,
                          num_linears: int = 0, total_linear_weights: int = 0,
                          embedding_bytes: int = 0, lm_head_bytes: int = 0,
                          tokenizer_bytes: int = 0) -> dict:
    sb = ledger_superblock_bytes(K, g, scale_fmt)
    delta_per_sb = sb["delta"]["bytes_per_superblock"]

    if total_linear_weights > 0:
        n_superblocks = total_linear_weights // QK_SUPER
    elif linear_in_features > 0 and num_linears > 0:
        
        total_weights = linear_in_features * linear_in_features * num_linears
        n_superblocks = total_weights // QK_SUPER
    else:
        n_superblocks = 0

    delta_payload = n_superblocks * delta_per_sb  
    current_payload = n_superblocks * sb["current"]["total_bytes"]
    base3_payload = current_payload - delta_payload

    
    phys_current = current_payload + embedding_bytes + lm_head_bytes
    phys_base3 = base3_payload + embedding_bytes + lm_head_bytes

    model_current = phys_current + tokenizer_bytes
    model_base3 = phys_base3 + tokenizer_bytes

    return {
        "K": K, "g": g, "scale_fmt": scale_fmt,
        "n_superblocks": n_superblocks,
        "delta_bytes_total": delta_payload,
        "delta_rel_payload": round(delta_payload / current_payload, 6) if current_payload > 0 else 0.0,
        "R_payload": {"current": current_payload, "base3": base3_payload},
        "R_phys_Q":  {"current": phys_current,    "base3": phys_base3},
        "R_model":   {"current": model_current,   "base3": model_base3},
        "per_superblock": sb,
    }
