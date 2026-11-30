from __future__ import annotations

import numpy as np
import torch

from .reconstruct import DualPlane, KPlane

__all__ = [
    "pack_dualplane", "unpack_dualplane", "bytes_per_block", "TritBlock",
    "pack_kplane", "unpack_kplane", "bytes_per_block_k",
    "pack_kplane_full", "unpack_kplane_full", "pack_outliers", "unpack_outliers",
    "pack_q4k6", "unpack_q4k6", "bytes_per_block_q4k6", "Q4K6_G",
]

class TritBlock:
    @staticmethod
    def qs_bytes(qk: int) -> int:
        if qk % 4 != 0:
            raise ValueError(f"block size QK={qk} must be a multiple of 4 (4 trits/byte)")
        return qk // 4

def bytes_per_block(qk: int) -> int:
    return 2 * TritBlock.qs_bytes(qk) + 2 * 2

def _pack_trits_2bit(codes: np.ndarray) -> np.ndarray:
    u = (codes.astype(np.int16) + 1).astype(np.uint8)
    if u.min() < 0 or u.max() > 2:
        raise ValueError("codes must be ternary {-1,0,+1}")
    u = u.reshape(-1, 4)
    return (u[:, 0] | (u[:, 1] << 2) | (u[:, 2] << 4) | (u[:, 3] << 6)).astype(np.uint8)

def _pack_trits_2bit_rows(codes2d: np.ndarray) -> np.ndarray:
    u = (codes2d.astype(np.int16) + 1).astype(np.uint8)
    if u.size and (u.min() < 0 or u.max() > 2):
        raise ValueError("codes must be ternary {-1,0,+1}")
    u = u.reshape(u.shape[0], -1, 4)
    return (u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)).astype(np.uint8)

def _unpack_trits_2bit(packed: np.ndarray, n: int) -> np.ndarray:
    b = packed.astype(np.uint8)
    u = np.empty((b.size, 4), dtype=np.uint8)
    u[:, 0] = b & 0x3; u[:, 1] = (b >> 2) & 0x3; u[:, 2] = (b >> 4) & 0x3; u[:, 3] = (b >> 6) & 0x3
    return (u.reshape(-1)[:n].astype(np.int16) - 1).astype(np.int8)

def _unpack_trits_2bit_rows(packed2d: np.ndarray, g: int) -> np.ndarray:
    b = packed2d.astype(np.uint8)
    u = np.empty((b.shape[0], b.shape[1], 4), dtype=np.uint8)
    u[:, :, 0] = b & 0x3; u[:, :, 1] = (b >> 2) & 0x3; u[:, :, 2] = (b >> 4) & 0x3; u[:, :, 3] = (b >> 6) & 0x3
    return (u.reshape(b.shape[0], -1).astype(np.int16) - 1).astype(np.int8)

def _pack_plane_strided(codes2d: np.ndarray, g: int) -> np.ndarray:
    if g % 128 != 0:
        raise ValueError(f"strided block size g={g} must be a multiple of 128")
    u = (codes2d.astype(np.int16) + 1).astype(np.uint8)
    if u.size and (u.min() < 0 or u.max() > 2):
        raise ValueError("codes must be ternary {-1,0,+1}")
    n, ng = u.shape[0], g // 128
    u = u.reshape(n, ng, 4, 32)
    b = (u[:, :, 0, :] | (u[:, :, 1, :] << 2) | (u[:, :, 2, :] << 4) | (u[:, :, 3, :] << 6))
    return b.astype(np.uint8).reshape(n, g // 4)

def _unpack_plane_strided(packed2d: np.ndarray, g: int) -> np.ndarray:
    b = packed2d.astype(np.uint8)
    n, ng = b.shape[0], g // 128
    b = b.reshape(n, ng, 32)
    u = np.empty((n, ng, 4, 32), dtype=np.uint8)
    u[:, :, 0, :] = b & 0x3; u[:, :, 1, :] = (b >> 2) & 0x3
    u[:, :, 2, :] = (b >> 4) & 0x3; u[:, :, 3, :] = (b >> 6) & 0x3
    return (u.reshape(n, g).astype(np.int16) - 1).astype(np.int8)

def pack_dualplane(dp: DualPlane) -> bytes:
    out, inn = dp.codes1.shape
    g = dp.group
    if inn % g != 0:
        raise ValueError(f"in-dim {inn} not divisible by block size {g}")
    if dp.has_outliers:
        raise NotImplementedError(
            "sparse FP outliers are not yet serialized into the block layout — they would be "
            "separate GGUF sparse tensors. Pack only pure dual-plane DualPlanes for now "
            "(the PyTorch DualTernaryLinear keeps outliers as buffers)."
        )
    nb = inn // g
    n = out * nb
    qb = TritBlock.qs_bytes(g)
    c1 = dp.codes1.cpu().numpy().reshape(n, g)
    c2 = dp.codes2.cpu().numpy().reshape(n, g)
    d1 = np.ascontiguousarray(dp.scale1.cpu().to(torch.float16).numpy()).reshape(n)
    d2 = np.ascontiguousarray(dp.scale2.cpu().to(torch.float16).numpy()).reshape(n)
    block = np.empty((n, bytes_per_block(g)), dtype=np.uint8)
    block[:, :qb] = _pack_plane_strided(c1, g)
    block[:, qb:2 * qb] = _pack_plane_strided(c2, g)
    block[:, 2 * qb:2 * qb + 2] = d1.view(np.uint8).reshape(n, 2)
    block[:, 2 * qb + 2:2 * qb + 4] = d2.view(np.uint8).reshape(n, 2)
    return block.tobytes()

def unpack_dualplane(data: bytes, out: int, inn: int, group: int) -> DualPlane:
    g = group
    nb = inn // g
    qb = TritBlock.qs_bytes(g)
    bpb = bytes_per_block(g)
    n = out * nb
    arr = np.frombuffer(data, dtype=np.uint8).reshape(n, bpb)
    c1 = _unpack_plane_strided(arr[:, :qb], g).reshape(out, inn)
    c2 = _unpack_plane_strided(arr[:, qb:2 * qb], g).reshape(out, inn)
    d1 = np.ascontiguousarray(arr[:, 2 * qb:2 * qb + 2]).view(np.float16).reshape(out, nb)
    d2 = np.ascontiguousarray(arr[:, 2 * qb + 2:2 * qb + 4]).view(np.float16).reshape(out, nb)
    return DualPlane(
        codes1=torch.from_numpy(c1),
        codes2=torch.from_numpy(c2),
        scale1=torch.from_numpy(d1.astype(np.float32)),
        scale2=torch.from_numpy(d2.astype(np.float32)),
        group=g,
    )

QK_SUPER = 256

def bytes_per_block_k(qk: int, k: int, g: int | None = None, asym: bool = False) -> int:
    nsub = qk // g if g else 1
    base = k * TritBlock.qs_bytes(qk) + k * nsub * 2
    if asym:
        base += k * nsub * 2
    return base

def _pack_kplane_blocks(kp: KPlane) -> bytes:
    out, inn = kp.shape
    g = kp.group
    K = kp.K
    asym = kp.has_offsets                                 
    if QK_SUPER % g != 0:
        raise ValueError(f"group {g} must divide the super-block {QK_SUPER}")
    if inn % QK_SUPER != 0:
        raise ValueError(f"in-dim {inn} not divisible by super-block {QK_SUPER}")
    nsub = QK_SUPER // g
    n_super = inn // QK_SUPER
    n = out * n_super
    qb = TritBlock.qs_bytes(QK_SUPER)
    bpb = bytes_per_block_k(QK_SUPER, K, g, asym=asym)
    block = np.empty((n, bpb), dtype=np.uint8)
    for k in range(K):
        c = kp.codes[k].cpu().numpy().reshape(n, QK_SUPER)
        block[:, k * qb:(k + 1) * qb] = _pack_plane_strided(c, QK_SUPER)
    off = K * qb
    for k in range(K):
        d = np.ascontiguousarray(kp.scales[k].cpu().to(torch.float16).numpy()).reshape(n, nsub)
        block[:, off + k * nsub * 2:off + (k + 1) * nsub * 2] = d.view(np.uint8).reshape(n, nsub * 2)
    if asym:                                              
        mu_off = K * qb + K * nsub * 2
        for k in range(K):
            ok = kp.offsets[k] if kp.offsets is not None else None
            if ok is not None:
                mu = np.ascontiguousarray(ok.cpu().to(torch.float16).numpy()).reshape(n, nsub)
            else:                                        
                mu = np.zeros((n, nsub), dtype=np.float16)
            block[:, mu_off + k * nsub * 2:mu_off + (k + 1) * nsub * 2] = mu.view(np.uint8).reshape(n, nsub * 2)
    return block.tobytes()

def pack_kplane(kp: KPlane) -> bytes:
    if kp.has_outliers:
        raise NotImplementedError(
            "this KPlane has FP outliers; the block layout can't carry them. Use pack_kplane_full "
            "(blocks + outlier sidecar) for the Python round-trip, or quantize outlier-free for GGUF."
        )
    return _pack_kplane_blocks(kp)

def unpack_kplane(data: bytes, out: int, inn: int, group: int, k: int, asym: bool = False) -> KPlane:
    g = group
    nsub = QK_SUPER // g
    n_super = inn // QK_SUPER
    qb = TritBlock.qs_bytes(QK_SUPER)
    bpb = bytes_per_block_k(QK_SUPER, k, g, asym=asym)
    n = out * n_super
    arr = np.frombuffer(data, dtype=np.uint8).reshape(n, bpb)
    codes = [
        torch.from_numpy(_unpack_plane_strided(arr[:, i * qb:(i + 1) * qb], QK_SUPER).reshape(out, inn))
        for i in range(k)
    ]
    off = k * qb
    scales = []
    for i in range(k):
        d = np.ascontiguousarray(
            arr[:, off + i * nsub * 2:off + (i + 1) * nsub * 2]).view(np.float16).reshape(out, n_super * nsub)
        scales.append(torch.from_numpy(d.astype(np.float32)))
    offsets = None
    if asym:                                             
        mu_off = k * qb + k * nsub * 2
        offsets = []
        for i in range(k):
            m = np.ascontiguousarray(
                arr[:, mu_off + i * nsub * 2:mu_off + (i + 1) * nsub * 2]).view(np.float16).reshape(out, n_super * nsub)
            offsets.append(torch.from_numpy(m.astype(np.float32)))
    return KPlane(codes=codes, scales=scales, group=g, offsets=offsets)

Q4K6_G = 32   

def bytes_per_block_q4k6(qk: int, k: int, g: int = Q4K6_G) -> int:
    if g != Q4K6_G:
        raise ValueError(f"q4k6 is g={Q4K6_G} only (assumption A1), got g={g}")
    nsub = qk // g
    return k * TritBlock.qs_bytes(qk) + k * nsub + k * 2

def _quantize_scales_q4k6(scales2d: np.ndarray, n_super: int, nsub: int) -> tuple[np.ndarray, np.ndarray]:
    s = np.ascontiguousarray(scales2d, dtype=np.float32).reshape(-1, n_super, nsub)
    amax = np.abs(s).max(axis=2)                                      
    super_f = (amax / 63.0).astype(np.float16).astype(np.float32)     
    denom = np.where(super_f > 0.0, super_f, 1.0)[:, :, None]
    u6 = np.clip(np.rint(np.abs(s) / denom), 0, 63).astype(np.uint8)
    u6 = np.where(super_f[:, :, None] > 0.0, u6, 0).astype(np.uint8)
    sign = (s < 0.0).astype(np.uint8)
    sub_byte = ((sign << 7) | (u6 & 0x3F)).astype(np.uint8)
    return sub_byte.reshape(s.shape[0], n_super * nsub), super_f.reshape(s.shape[0], n_super).astype(np.float16)

def _decode_scales_q4k6(sub: np.ndarray, super_f16: np.ndarray, nsub: int) -> np.ndarray:
    n = sub.shape[0]
    sign = ((sub >> 7) & 1).astype(np.uint32)
    u6 = (sub & 0x3F).astype(np.float32)
    sup = np.broadcast_to(super_f16.astype(np.float32), (n, nsub)).copy()
    bits = sup.view(np.uint32)
    bits ^= (sign << 31)
    return (bits.view(np.float32) * u6).astype(np.float32)

def pack_q4k6(kp: KPlane) -> bytes:
    if kp.has_outliers:
        raise NotImplementedError("q4k6 has no outlier sidecar; quantize outlier-free for GGUF")
    if kp.has_offsets:
        raise NotImplementedError("q4k6 is symmetric (no mu offsets); it is a scale format, not asym")
    out, inn = kp.shape
    K, g = kp.K, kp.group
    if g != Q4K6_G:
        raise ValueError(f"q4k6 requires group={Q4K6_G} (assumption A1), got {g}")
    if inn % QK_SUPER != 0:
        raise ValueError(f"in-dim {inn} not divisible by super-block {QK_SUPER}")
    nsub = QK_SUPER // g
    n_super = inn // QK_SUPER
    n = out * n_super
    qb = TritBlock.qs_bytes(QK_SUPER)
    bpb = bytes_per_block_q4k6(QK_SUPER, K, g)
    sub_off, sup_off = K * qb, K * qb + K * nsub
    block = np.zeros((n, bpb), dtype=np.uint8)
    for k in range(K):                                    
        c = kp.codes[k].cpu().numpy().reshape(n, QK_SUPER)
        block[:, k * qb:(k + 1) * qb] = _pack_plane_strided(c, QK_SUPER)
    for k in range(K):                                    
        scales_k = kp.scales[k].cpu().to(torch.float32).numpy()   
        sub_byte, super_f16 = _quantize_scales_q4k6(scales_k, n_super, nsub)
        block[:, sub_off + k * nsub:sub_off + (k + 1) * nsub] = sub_byte.reshape(n, nsub)
        sup = np.ascontiguousarray(super_f16).reshape(n, 1).view(np.uint8).reshape(n, 2)
        block[:, sup_off + k * 2:sup_off + (k + 1) * 2] = sup
    return block.tobytes()

def unpack_q4k6(data: bytes, out: int, inn: int, K: int, g: int = Q4K6_G) -> KPlane:
    if g != Q4K6_G:
        raise ValueError(f"q4k6 is g={Q4K6_G} only (assumption A1), got g={g}")
    nsub = QK_SUPER // g
    n_super = inn // QK_SUPER
    n = out * n_super
    qb = TritBlock.qs_bytes(QK_SUPER)
    bpb = bytes_per_block_q4k6(QK_SUPER, K, g)
    sub_off, sup_off = K * qb, K * qb + K * nsub
    arr = np.frombuffer(data, dtype=np.uint8).reshape(n, bpb)
    codes, scales = [], []
    for k in range(K):
        c = _unpack_plane_strided(arr[:, k * qb:(k + 1) * qb], QK_SUPER).reshape(out, inn)
        codes.append(torch.from_numpy(c))
        sub = arr[:, sub_off + k * nsub:sub_off + (k + 1) * nsub]
        sup = np.ascontiguousarray(arr[:, sup_off + k * 2:sup_off + (k + 1) * 2]).view(np.float16).reshape(n, 1)
        s = _decode_scales_q4k6(sub, sup, nsub)                            
        scales.append(torch.from_numpy(s.reshape(out, n_super * nsub).astype(np.float32)))
    return KPlane(codes=codes, scales=scales, group=g)

def pack_outliers(idx: torch.Tensor, val: torch.Tensor) -> bytes:
    if idx is None or idx.numel() == 0:
        return np.uint32(0).tobytes()
    i = np.ascontiguousarray(idx.cpu().to(torch.int64).numpy())
    v = np.ascontiguousarray(val.cpu().to(torch.float16).numpy())
    if i.shape != v.shape:
        raise ValueError(f"outlier idx/val length mismatch: {i.shape} vs {v.shape}")
    return np.uint32(i.size).tobytes() + i.tobytes() + v.tobytes()

def unpack_outliers(data: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    count = int(np.frombuffer(data[:4], dtype=np.uint32)[0])
    if count == 0:
        return torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.float32)
    i0 = 4
    i1 = i0 + count * 8
    idx = np.frombuffer(data[i0:i1], dtype=np.int64)
    val = np.frombuffer(data[i1:i1 + count * 2], dtype=np.float16)
    return torch.from_numpy(idx.copy()), torch.from_numpy(val.astype(np.float32))

def pack_kplane_full(kp: KPlane) -> tuple[bytes, bytes]:
    blocks = _pack_kplane_blocks(kp)
    side = pack_outliers(kp.outlier_idx, kp.outlier_val) if kp.has_outliers else pack_outliers(None, None)
    return blocks, side

def unpack_kplane_full(blocks: bytes, outliers: bytes, out: int, inn: int, group: int, k: int) -> KPlane:
    kp = unpack_kplane(blocks, out, inn, group, k)
    idx, val = unpack_outliers(outliers)
    if idx.numel():
        kp.outlier_idx = idx
        kp.outlier_val = val
    return kp
