from __future__ import annotations

import numpy as np
import torch

from .reconstruct import DualPlane, KPlane

__all__ = [
    "pack_dualplane", "unpack_dualplane", "bytes_per_block", "TritBlock",
    "pack_kplane", "unpack_kplane", "bytes_per_block_k",
    "pack_kplane_full", "unpack_kplane_full", "pack_outliers", "unpack_outliers",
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

def bytes_per_block_k(qk: int, k: int, g: int | None = None) -> int:
    nsub = qk // g if g else 1
    return k * TritBlock.qs_bytes(qk) + k * nsub * 2

def _pack_kplane_blocks(kp: KPlane) -> bytes:
    out, inn = kp.shape
    g = kp.group
    K = kp.K
    if QK_SUPER % g != 0:
        raise ValueError(f"group {g} must divide the super-block {QK_SUPER}")
    if inn % QK_SUPER != 0:
        raise ValueError(f"in-dim {inn} not divisible by super-block {QK_SUPER}")
    nsub = QK_SUPER // g
    n_super = inn // QK_SUPER
    n = out * n_super
    qb = TritBlock.qs_bytes(QK_SUPER)
    bpb = bytes_per_block_k(QK_SUPER, K, g)
    block = np.empty((n, bpb), dtype=np.uint8)
    for k in range(K):
        c = kp.codes[k].cpu().numpy().reshape(n, QK_SUPER)
        block[:, k * qb:(k + 1) * qb] = _pack_plane_strided(c, QK_SUPER)
    off = K * qb
    for k in range(K):
        d = np.ascontiguousarray(kp.scales[k].cpu().to(torch.float16).numpy()).reshape(n, nsub)
        block[:, off + k * nsub * 2:off + (k + 1) * nsub * 2] = d.view(np.uint8).reshape(n, nsub * 2)
    return block.tobytes()

def pack_kplane(kp: KPlane) -> bytes:
    if kp.has_outliers:
        raise NotImplementedError(
            "this KPlane has FP outliers; the block layout can't carry them. Use pack_kplane_full "
            "(blocks + outlier sidecar) for the Python round-trip, or quantize outlier-free for GGUF."
        )
    return _pack_kplane_blocks(kp)

def unpack_kplane(data: bytes, out: int, inn: int, group: int, k: int) -> KPlane:
    g = group
    nsub = QK_SUPER // g
    n_super = inn // QK_SUPER
    qb = TritBlock.qs_bytes(QK_SUPER)
    bpb = bytes_per_block_k(QK_SUPER, k, g)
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
