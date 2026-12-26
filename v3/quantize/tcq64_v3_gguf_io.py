#!/usr/bin/env python3
"""
Exact bit-level packer, unpacker, and GGUF v3 helpers for Sasori v3.0:
  - TCQ64-P  (GGML_TYPE_TCQ64   = 51, blck_size=128, type_size=34 B, 2,176 B / 64x128 tile-sb, 2.125 bpw)
  - TCQ64_3S (GGML_TYPE_TCQ64_3 = 52, blck_size=128, type_size=50 B, 3,200 B / 64x128 tile-sb, 3.125 bpw)

Sub-tile-packed layout (matches llama_sasori_v3/ggml/src/ggml-cpu/ops.cpp byte-for-byte):
  tcq.v3_packed = true, tcq.tail_biting = true (always exact 64-row closed-cycle tail-biting):
    Bytes    0..2047 : 32 groups x 64 bytes.
                       Byte 64*g + 4*ri + c  (ri in 0..15, c in 0..3) packs:
                         bits [1:0] = u[ri +  0, c] (st = 0)
                         bits [3:2] = u[ri + 16, c] (st = 1)
                         bits [5:4] = u[ri + 32, c] (st = 2)
                         bits [7:6] = u[ri + 48, c] (st = 3)
  TCQ64-P (51):
    Bytes 2048..2175 : uint16_t d[64] (IEEE 754 FP16 row scales).
  TCQ64_3S (52, tcq.sign_sep = true, NO tcq.livro_hi.*):
    Bytes 2048..3071 : 32 groups x 4 uint64_t LE sign masks m_sign at 2048 + 32*g + 8*st,
                       bit = 4*ri + c  (1 = negative, 0 = positive).
                       tcq.livro stores 64 non-negative magnitudes C_mag[0..63] in [0, 127].
    Bytes 3072..3199 : uint16_t d[64] (IEEE 754 FP16 row scales).
"""

import struct
import sys
import numpy as np

_V21_DIR = "/home/antigravity/sasori_research/sasori_v2_1_15b"
_V24_DIR = "/home/antigravity/sasori_research/sasori_v2_4_15b"
for _p in (_V24_DIR, _V21_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tcq64_v24_gguf_io import (  # noqa: E402, F401
    GGML_TYPE_TCQ64,
    GGML_TYPE_TCQ64_3,
    TCQ64_BLCK_SIZE,
    TCQ64_TYPE_SIZE,
    TCQ64_TILE_ROWS,
    TCQ64_SB_BYTES,
    TCQ64_3_BLCK_SIZE,
    TCQ64_3_TYPE_SIZE,
    TCQ64_3_TILE_ROWS,
    TCQ64_3_SB_BYTES,
    GGUF_TYPE_UINT8,
    GGUF_TYPE_INT8,
    GGUF_TYPE_UINT16,
    GGUF_TYPE_INT16,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_UINT64,
    GGUF_TYPE_INT64,
    GGUF_TYPE_FLOAT64,
    _verify_bitshift_states,
    read_gguf_header,
    write_gguf_v3,
)

_BIT_WEIGHTS_U64 = (np.uint64(1) << np.arange(64, dtype=np.uint64))


def _pack_u_v3(u_5d: np.ndarray) -> np.ndarray:
    """
    u_5d: shape (nt, nsb, 32, 64, 4), values in 0..3.
    Returns (nt, nsb, 2048) uint8 in v3_packed sub-tile layout:
      byte[64*g + 4*ri + c] = u[ri+0,c] | (u[ri+16,c]<<2) | (u[ri+32,c]<<4) | (u[ri+48,c]<<6)
    """
    nt, nsb, g, r, c = u_5d.shape
    assert g == 32 and r == 64 and c == 4
    u_st = u_5d.reshape(nt, nsb, 32, 4, 16, 4)  # (nt, nsb, g, st, ri, c)
    packed = (
        u_st[:, :, :, 0, :, :]
        | (u_st[:, :, :, 1, :, :] << np.uint8(2))
        | (u_st[:, :, :, 2, :, :] << np.uint8(4))
        | (u_st[:, :, :, 3, :, :] << np.uint8(6))
    ).astype(np.uint8)  # (nt, nsb, g, ri, c)
    return packed.reshape(nt, nsb, 2048)


def _unpack_u_v3(sym_bytes: np.ndarray) -> np.ndarray:
    """
    sym_bytes: shape (nt, nsb, 2048) uint8 in v3_packed sub-tile layout.
    Returns u_5d of shape (nt, nsb, 32, 64, 4), values in 0..3.
    """
    nt, nsb, nb = sym_bytes.shape
    assert nb == 2048
    p = sym_bytes.reshape(nt, nsb, 32, 16, 4)  # (nt, nsb, g, ri, c)
    u_st = np.stack([
        p & np.uint8(3),
        (p >> np.uint8(2)) & np.uint8(3),
        (p >> np.uint8(4)) & np.uint8(3),
        (p >> np.uint8(6)) & np.uint8(3),
    ], axis=3)  # (nt, nsb, g, st, ri, c)
    return u_st.reshape(nt, nsb, 32, 64, 4)


def pack_tcq64_v3_tensor(states_nk: np.ndarray, d_fp16_nb: np.ndarray) -> bytes:
    """
    Pack (N, K) uint8 states in [0..63] and (N, K//128) float16 scales into
    exact Sasori v3.0 TCQ64-P (type=51, v3_packed=true, tail_biting=true) bytes.
    """
    states = np.asarray(states_nk, dtype=np.uint8)
    N, K = states.shape
    assert K % TCQ64_BLCK_SIZE == 0 and N % TCQ64_TILE_ROWS == 0
    assert states.max() < 64
    nt, nsb = N // 64, K // 128

    d_u16 = np.asarray(d_fp16_nb, dtype=np.float16).view(np.uint16)
    assert d_u16.shape == (N, nsb)

    s_5d = states.reshape(nt, 64, nsb, 32, 4).transpose(0, 2, 3, 1, 4)
    _verify_bitshift_states(s_5d, tail_biting=True)

    sym_bytes = _pack_u_v3(s_5d & np.uint8(3))
    d_t = d_u16.reshape(nt, 64, nsb).transpose(0, 2, 1)
    d_bytes = np.ascontiguousarray(d_t, dtype="<u2").view(np.uint8).reshape(nt, nsb, 128)

    raw = np.concatenate([sym_bytes, d_bytes], axis=2).tobytes()
    assert len(raw) == nt * nsb * TCQ64_SB_BYTES == N * nsb * TCQ64_TYPE_SIZE
    return raw


def unpack_tcq64_v3_tensor(
    raw: bytes, K: int, N: int, C_w_i8: np.ndarray, escala: float
) -> np.ndarray:
    """Exact bit-level dequantizer for Sasori v3.0 TCQ64-P (51)."""
    assert K % TCQ64_BLCK_SIZE == 0 and N % TCQ64_TILE_ROWS == 0
    nt, nsb = N // 64, K // 128
    assert len(raw) == nt * nsb * TCQ64_SB_BYTES
    C_f32 = np.asarray(C_w_i8, dtype=np.int8).astype(np.float32)
    assert C_f32.shape == (64,)
    esc_f32 = np.float32(escala)

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nt, nsb, TCQ64_SB_BYTES)
    u = _unpack_u_v3(buf[:, :, :2048])
    d_f32 = np.ascontiguousarray(buf[:, :, 2048:2176]).view("<u2").reshape(nt, nsb, 64).view(np.float16).astype(np.float32)

    s = ((u[:, :, :, 61, :] << np.uint8(4)) | (u[:, :, :, 62, :] << np.uint8(2)) | u[:, :, :, 63, :]) & np.uint8(63)
    W = np.empty((nt, nsb, 32, 64, 4), dtype=np.float32)
    for r in range(64):
        s = ((s << np.uint8(2)) | u[:, :, :, r, :]) & np.uint8(63)
        W[:, :, :, r, :] = (d_f32[:, :, r][:, :, None, None] * esc_f32) * C_f32[s]
    return W.transpose(0, 3, 1, 2, 4).reshape(N, K)


def pack_tcq64_3s_v3_tensor(states128_nk: np.ndarray, d_fp16_nb: np.ndarray) -> bytes:
    """
    Pack (N, K) uint8 combined indices in [0..127] (state | (sign_bit << 6)) and
    (N, K//128) float16 scales into exact Sasori v3.0 TCQ64_3S
    (type=52, v3_packed=true, sign_sep=true, tail_biting=true) bytes.
    """
    st = np.asarray(states128_nk, dtype=np.uint8)
    N, K = st.shape
    assert K % TCQ64_3_BLCK_SIZE == 0 and N % TCQ64_3_TILE_ROWS == 0
    assert st.max() < 128
    nt, nsb = N // 64, K // 128

    d_u16 = np.asarray(d_fp16_nb, dtype=np.float16).view(np.uint16)
    assert d_u16.shape == (N, nsb)

    st_5d = st.reshape(nt, 64, nsb, 32, 4).transpose(0, 2, 3, 1, 4)
    s_5d = st_5d & np.uint8(63)
    _verify_bitshift_states(s_5d, tail_biting=True)

    sym_bytes = _pack_u_v3(s_5d & np.uint8(3))

    # m_sign at 2048 + 32*g + 8*st, bit = 4*ri + c
    b_5d = ((st_5d >> np.uint8(6)) & np.uint8(1)).astype(np.uint64)
    b_6d = b_5d.reshape(nt, nsb, 32, 4, 64)
    masks_u64 = (b_6d * _BIT_WEIGHTS_U64).sum(axis=-1, dtype=np.uint64)
    b_bytes = np.ascontiguousarray(masks_u64, dtype="<u8").view(np.uint8).reshape(nt, nsb, 1024)

    d_t = d_u16.reshape(nt, 64, nsb).transpose(0, 2, 1)
    d_bytes = np.ascontiguousarray(d_t, dtype="<u2").view(np.uint8).reshape(nt, nsb, 128)

    raw = np.concatenate([sym_bytes, b_bytes, d_bytes], axis=2).tobytes()
    assert len(raw) == nt * nsb * TCQ64_3_SB_BYTES == N * nsb * TCQ64_3_TYPE_SIZE
    return raw


def unpack_tcq64_3s_v3_tensor(
    raw: bytes, K: int, N: int, C_mag_i8: np.ndarray, escala: float
) -> np.ndarray:
    """Exact bit-level dequantizer for Sasori v3.0 TCQ64_3S (52, sign_sep=true)."""
    assert K % TCQ64_3_BLCK_SIZE == 0 and N % TCQ64_3_TILE_ROWS == 0
    nt, nsb = N // 64, K // 128
    assert len(raw) == nt * nsb * TCQ64_3_SB_BYTES
    C_mag = np.asarray(C_mag_i8, dtype=np.int8)
    assert C_mag.shape == (64,) and int(C_mag.min()) >= 0
    C_comb = np.concatenate([C_mag, -C_mag], axis=0).astype(np.float32)
    esc_f32 = np.float32(escala)

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nt, nsb, TCQ64_3_SB_BYTES)
    u = _unpack_u_v3(buf[:, :, :2048])
    masks_u64 = np.ascontiguousarray(buf[:, :, 2048:3072]).view("<u8").reshape(nt, nsb, 32, 4)
    d_f32 = np.ascontiguousarray(buf[:, :, 3072:3200]).view("<u2").reshape(nt, nsb, 64).view(np.float16).astype(np.float32)

    bit_shifts = np.arange(64, dtype=np.uint64)
    b = ((masks_u64[..., None] >> bit_shifts) & np.uint64(1)).astype(np.uint8).reshape(nt, nsb, 32, 64, 4)

    s = ((u[:, :, :, 61, :] << np.uint8(4)) | (u[:, :, :, 62, :] << np.uint8(2)) | u[:, :, :, 63, :]) & np.uint8(63)
    W = np.empty((nt, nsb, 32, 64, 4), dtype=np.float32)
    for r in range(64):
        s = ((s << np.uint8(2)) | u[:, :, :, r, :]) & np.uint8(63)
        idx = s | (b[:, :, :, r, :] << np.uint8(6))
        W[:, :, :, r, :] = (d_f32[:, :, r][:, :, None, None] * esc_f32) * C_comb[idx]
    return W.transpose(0, 3, 1, 2, 4).reshape(N, K)


def _scalar_ops_cpp_ref_v3(raw: bytes, K: int, N: int, C_i8: np.ndarray, escala: float, is_3s: bool) -> np.ndarray:
    """Direct port of llama_sasori_v3/ggml/src/ggml-cpu/ops.cpp tcq64_scan_tile_scalar_v3."""
    sb_bytes = TCQ64_3_SB_BYTES if is_3s else TCQ64_SB_BYTES
    d_off = 3072 if is_3s else 2048
    nsb = K // 128
    tile_bytes = nsb * sb_bytes
    out = np.empty((N, K), dtype=np.float32)
    C_u8 = (np.asarray(C_i8, dtype=np.int8).astype(np.int32) + 128).astype(np.uint8)
    for r in range(N):
        tile_off = (r // 64) * tile_bytes
        ri_full = r % 64
        st = ri_full >> 4
        ri = ri_full & 15
        rm1 = (ri_full + 63) & 63
        rm2 = (ri_full + 62) & 63
        st1, ri1 = rm1 >> 4, rm1 & 15
        st2, ri2 = rm2 >> 4, rm2 & 15
        for sb in range(nsb):
            ib = tile_off + sb * sb_bytes
            (d16,) = struct.unpack_from("<e", raw, ib + d_off + 2 * ri_full)
            sc = np.float32(d16) * np.float32(escala)
            for g in range(32):
                cg = ib + 64 * g
                bm = struct.unpack_from("<Q", raw, ib + 2048 + 32 * g + 8 * st)[0] if is_3s else 0
                for c in range(4):
                    u0 = (raw[cg + 4 * ri + c] >> (2 * st)) & 3
                    u1 = (raw[cg + 4 * ri1 + c] >> (2 * st1)) & 3
                    u2 = (raw[cg + 4 * ri2 + c] >> (2 * st2)) & 3
                    s = (u2 << 4) | (u1 << 2) | u0
                    if is_3s:
                        flag = ((bm >> (4 * ri + c)) & 1) != 0
                        w_u8 = ((0 - int(C_u8[s])) & 0xFF) if flag else int(C_u8[s])
                    else:
                        w_u8 = int(C_u8[s])
                    w_s8 = w_u8 - 128
                    out[r, 128 * sb + 4 * g + c] = sc * np.float32(w_s8)
    return out


def _run_unit_tests():
    rng = np.random.default_rng(20261226)
    N, K = 128, 256
    C2_i8 = rng.integers(-127, 128, size=64, dtype=np.int8)
    C3_mag_i8 = rng.integers(0, 128, size=64, dtype=np.int8)
    C3_comb = np.concatenate([C3_mag_i8, -C3_mag_i8]).astype(np.float32)
    escala = 0.02389055
    d_fp16 = rng.uniform(0.005, 0.2, size=(N, K // 128)).astype(np.float16)

    nt, nsb = N // 64, K // 128
    u = rng.integers(0, 4, size=(nt, nsb, 32, 64, 4), dtype=np.uint8)
    s = ((u[:, :, :, 61, :] << 4) | (u[:, :, :, 62, :] << 2) | u[:, :, :, 63, :]) & 63
    s_5d = np.empty_like(u)
    for r in range(64):
        s = ((s << 2) | u[:, :, :, r, :]) & 63
        s_5d[:, :, :, r, :] = s
    b_5d = rng.integers(0, 2, size=u.shape, dtype=np.uint8)

    states2 = s_5d.transpose(0, 3, 1, 2, 4).reshape(N, K)
    states3 = (s_5d | (b_5d << 6)).transpose(0, 3, 1, 2, 4).reshape(N, K)
    d_rep = d_fp16.astype(np.float32).repeat(128, axis=1)
    w2_ref = (d_rep * np.float32(escala)) * C2_i8.astype(np.float32)[states2]
    w3_ref = (d_rep * np.float32(escala)) * C3_comb[states3]

    raw2 = pack_tcq64_v3_tensor(states2, d_fp16)
    e2_unp = float(np.max(np.abs(w2_ref - unpack_tcq64_v3_tensor(raw2, K, N, C2_i8, escala))))
    e2_cpp = float(np.max(np.abs(w2_ref - _scalar_ops_cpp_ref_v3(raw2, K, N, C2_i8, escala, False))))

    raw3 = pack_tcq64_3s_v3_tensor(states3, d_fp16)
    e3_unp = float(np.max(np.abs(w3_ref - unpack_tcq64_3s_v3_tensor(raw3, K, N, C3_mag_i8, escala))))
    e3_cpp = float(np.max(np.abs(w3_ref - _scalar_ops_cpp_ref_v3(raw3, K, N, C3_mag_i8, escala, True))))

    print(f"TCQ64-P  len={len(raw2)} unpack_err={e2_unp:.3e} ops.cpp_ref_err={e2_cpp:.3e}")
    print(f"TCQ64_3S len={len(raw3)} unpack_err={e3_unp:.3e} ops.cpp_ref_err={e3_cpp:.3e}")
    assert e2_unp == 0.0 and e2_cpp == 0.0 and e3_unp == 0.0 and e3_cpp == 0.0
    print("ALL tcq64_v3_gguf_io.py UNIT TESTS PASSED (0.000e+00).")


if __name__ == "__main__":
    _run_unit_tests()
