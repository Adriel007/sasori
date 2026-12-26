#!/usr/bin/env python3
"""
Phase 16 Step 1B: Full Production Quantization for Sasori v3.0 (Qwen2.5-1.5B, 196 matrices).
Produces:
  1) sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-f16emb.gguf     (196 TCQ64-P, v3_packed=true, tb4)
  2) sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-compact.gguf    (192 TCQ64-P + 4 Q4_0 + Q4_0 emb)
  3) sasori_v3_0_15b/qwen2.5-1.5b-TCQ64_3S-v3-f16emb.gguf  (196 TCQ64_3S, v3_packed=true, sign_sep=true, tb4)

Locked Sasori v3.0 configuration (PREREGISTRATION_V3_0.md / Stage 16-0 Go/No-Go):
  - full_b050 (beta=0.50, lam=0.01, pre-rotation)
  - Q1Q2: gamma = 0.25 curvature-weighted Viterbi (s_out_norm clipped [0.05, 20.0],
          w_row = (s_out_norm^0.25) * sc_t^2 normalized to mean 1 per 64-row tile)
          + descending trace(H_rot_block) Block Energy Ordering across K/128 blocks
  - tb_mode = 4 (tcq.tail_biting = true)
  - n_bcd = 1
  - Q3 EM dropped
  - 2-bit CB: results/v2_2_sprint/lever2a_ablations/universal_gauss_cb64.npy (alpha=1.05)
  - 3-bit 3S CB: results/v3_0_gonogo/universal_halfgauss_cb64_3s.npy (alpha=1.00, sign-separated)
  - Symmetric calibration on wiki.train.raw (32x512) ONLY.

STRICT BLINDNESS: NEVER touches any blind corpus or wiki.test.raw.
"""

import ctypes
import gc
import hashlib
import json
import os
import struct
import sys
import time
import numpy as np
from safetensors import safe_open
import torch

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
torch.set_num_threads(4)

ROOT = "/home/antigravity/sasori_research"
V21_DIR = os.path.join(ROOT, "sasori_v2_1_15b")
V24_DIR = os.path.join(ROOT, "sasori_v2_4_15b")
V3_DIR = os.path.join(ROOT, "sasori_v3_0_15b")
PTQ_LAB = os.path.join(ROOT, "algo/ptq_lab")
for p in (V3_DIR, V24_DIR, V21_DIR, PTQ_LAB):
    if p not in sys.path:
        sys.path.insert(0, p)

from ptq_core import make_hadamard_128, deterministic_rademacher, quantize_int8_sym
from q4_0_io import GGML_TYPE_Q4_0, pack_q4_0_array, verify_q4_0_stats
from tcq64_v3_gguf_io import (
    GGML_TYPE_TCQ64,
    GGML_TYPE_TCQ64_3,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT8,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    pack_tcq64_v3_tensor,
    pack_tcq64_3s_v3_tensor,
    unpack_tcq64_v3_tensor,
    unpack_tcq64_3s_v3_tensor,
    read_gguf_header,
    write_gguf_v3,
)

SAFETENSORS_PATH = os.path.join(ROOT, "models/qwen2.5-1.5b/model.safetensors")
CACHE_DIR = os.path.join(V21_DIR, "cache")
F16_GGUF = os.path.join(V21_DIR, "qwen2.5-1.5b-f16.gguf")
FISHER_PT = os.path.join(ROOT, "results/v2_4_final/fisher_sout_196.pt")
UNIV_CB2_PATH = os.path.join(ROOT, "results/v2_2_sprint/lever2a_ablations/universal_gauss_cb64.npy")
UNIV_CB3S_PATH = os.path.join(ROOT, "results/v3_0_gonogo/universal_halfgauss_cb64_3s.npy")
V3_SO = os.path.join(V3_DIR, "fast_tcq64_v3.so")

OUT_TCQ2_F16 = os.path.join(V3_DIR, "qwen2.5-1.5b-TCQ64-v3-f16emb.gguf")
OUT_TCQ2_CMP = os.path.join(V3_DIR, "qwen2.5-1.5b-TCQ64-v3-compact.gguf")
OUT_TCQ3S_F16 = os.path.join(V3_DIR, "qwen2.5-1.5b-TCQ64_3S-v3-f16emb.gguf")
STATS_JSON = os.path.join(ROOT, "results/v3_0_final/quantize_v3_stats.json")
V24_STATS_JSON = os.path.join(ROOT, "results/v2_4_final/quantize_v24_stats.json")
DEV_SUMMARY_JSON = os.path.join(ROOT, "results/v3_0_gonogo/dev_ablations_v3_summary.json")

COMPACT_PROTECT_SET = {
    "blk.3.ffn_up.weight",
    "blk.4.ffn_up.weight",
    "blk.6.ffn_up.weight",
    "blk.8.ffn_up.weight",
}

BETA = 0.50
LAM = 0.01
GAMMA = 0.25
TB_MODE = 4
N_BCD = 1
ALPHA_2BIT = 1.05
ALPHA_3S = 1.00
FP16_MIN_NORMAL = 6.103515625e-5
N_LAYERS = 28
GGML_SCALAR_BYTES = {0: 4, 1: 2, 30: 2}

PROJS = [
    ("q_proj",    "self_attn.q_proj", "attn_q",      "attn_in"),
    ("k_proj",    "self_attn.k_proj", "attn_k",      "attn_in"),
    ("v_proj",    "self_attn.v_proj", "attn_v",      "attn_in"),
    ("o_proj",    "self_attn.o_proj", "attn_output", "o_in"),
    ("gate_proj", "mlp.gate_proj",    "ffn_gate",    "mlp_in"),
    ("up_proj",   "mlp.up_proj",      "ffn_up",      "mlp_in"),
    ("down_proj", "mlp.down_proj",    "ffn_down",    "down_in"),
]

GROUPS = [
    ("attn_in", [PROJS[0], PROJS[1], PROJS[2]]),
    ("o_in",    [PROJS[3]]),
    ("mlp_in",  [PROJS[4], PROJS[5]]),
    ("down_in", [PROJS[6]]),
]

# Load production C kernel + MKL sgemm pointer
_LIB = ctypes.CDLL(V3_SO)
_LIB.gptq_block_tcq64_v3_avx512.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
]
_LIB.gptq_block_tcq64_3s_avx512.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
]
_LIB.bcd_scales_tcq64_v3_avx512.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint16),
]
_LIB.bcd_scales_tcq64_v3_avx512.restype = ctypes.c_int

_TORCH_LIB = ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cpu.so"))
_SGEMM_PTR = ctypes.cast(_TORCH_LIB.sgemm_, ctypes.c_void_p)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def rotate_weight(W: torch.Tensor, H128: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    out, K = W.shape
    nb = K // 128
    Ws = (W.float() * signs.unsqueeze(0)).view(out, nb, 128)
    return (Ws @ H128).reshape(out, K)


def rotate_hessian(H: torch.Tensor, H128: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    K = H.shape[0]
    nb = K // 128
    Hs = H.float() * signs.unsqueeze(1) * signs.unsqueeze(0)
    H_tmp = (Hs.view(K * nb, 128) @ H128).view(nb, 128, K)
    del Hs
    H_rot = (H128 @ H_tmp).view(K, K)
    del H_tmp
    return (H_rot + H_rot.T).mul_(0.5)


def chol_inv_upper_spd(Hd: torch.Tensor):
    used_fp64 = False
    try:
        L = torch.linalg.cholesky(Hd)
        Hi = torch.cholesky_inverse(L)
        del L
        H_inv_chol = torch.linalg.cholesky(Hi, upper=True)
        del Hi
        if torch.isfinite(H_inv_chol).all():
            return H_inv_chol, Hd, used_fp64
        raise RuntimeError("Non-finite FP32 H_inv_chol")
    except RuntimeError:
        used_fp64 = True
        Hd64 = Hd.double().clone()
        diag64 = torch.diagonal(Hd64)
        damp64 = LAM * max(float(diag64.mean().item()), 1e-12)
        for mult in (1.0, 2.0, 5.0, 10.0):
            try:
                L = torch.linalg.cholesky(Hd64)
                break
            except RuntimeError:
                diag64.add_(damp64 * mult)
        else:
            evals, evecs = torch.linalg.eigh(Hd64)
            evals = torch.clamp(evals, min=damp64)
            Hd64 = evecs @ torch.diag(evals) @ evecs.T
            L = torch.linalg.cholesky(Hd64)
        H_damped = Hd64.float()
        Hi = torch.cholesky_inverse(L)
        H_inv_chol = torch.linalg.cholesky(Hi, upper=True).float()
        del Hd64, L, Hi
        return H_inv_chol, H_damped, used_fp64


def prepare_h_v3_ordered(H_train: torch.Tensor, H128: torch.Tensor, signs: torch.Tensor):
    """Prepare full_b050 rotated Hessian + descending trace(H_rot_block) Block Energy Ordering."""
    d_diag = torch.diagonal(H_train).float().clone()
    d_diag[d_diag == 0] = 1.0
    mean_d = max(float(d_diag.mean().item()), 1e-12)
    damp = LAM * mean_d
    H_reg = H_train.float().clone().mul_(1.0 - BETA)
    torch.diagonal(H_reg).copy_(d_diag + damp)
    H_rot = rotate_hessian(H_reg, H128, signs)
    del H_reg

    K = H_rot.shape[0]
    nb = K // 128
    H_diag_rot = torch.diagonal(H_rot).numpy()
    blk_tr = np.array([float(H_diag_rot[b * 128 : (b + 1) * 128].sum()) for b in range(nb)], dtype=np.float64)
    perm_blocks = np.argsort(-blk_tr)
    p_cols = np.concatenate([np.arange(b * 128, (b + 1) * 128) for b in perm_blocks])
    p_cols_t = torch.from_numpy(p_cols)

    H_rot_p = H_rot[p_cols][:, p_cols].contiguous()
    H_inv_chol_p, H_damped_p, used_fp64 = chol_inv_upper_spd(H_rot_p)
    del H_rot_p
    return H_rot, H_inv_chol_p, H_damped_p, perm_blocks, p_cols_t, used_fp64


def compute_so_pow(s_out_t: torch.Tensor, gamma: float) -> np.ndarray:
    """Exact Stage 16-0 formula: s_out_norm mean-1 per 64-row tile, clipped [0.05, 20.0], ** gamma."""
    N = s_out_t.shape[0]
    so = s_out_t.float().numpy().reshape(N // 64, 64)
    so_m = np.maximum(so.mean(axis=1, keepdims=True), 1e-30)
    so_norm = np.clip(so / so_m, 0.05, 20.0)
    return (so_norm ** gamma).reshape(N).astype(np.float32)


def make_w_row_block(so_pow: np.ndarray, sc_v: np.ndarray) -> np.ndarray:
    """Combine (s_out_norm ** gamma) with sc_v^2, normalized to mean 1 per 64-row tile."""
    raw = (so_pow * (sc_v * sc_v)).reshape(-1, 64)
    m = np.maximum(raw.mean(axis=1, keepdims=True), 1e-30)
    return np.ascontiguousarray((raw / m).reshape(-1).astype(np.float32))


def quantize_one_matrix_v3(
    W_work: torch.Tensor,
    H_inv_chol_p: torch.Tensor,
    H_inv_chol_p_np: np.ndarray,
    H_damped_p_np: np.ndarray,
    so_pow: np.ndarray,
    C_use: np.ndarray,
    C_bcd: np.ndarray,
    perm_blocks: np.ndarray,
    is_3s: bool,
    tb_mode: int = TB_MODE,
    n_bcd: int = N_BCD,
):
    N, K = W_work.shape
    nb = K // 128

    Wr_v = W_work.view(N, nb, 128)
    s_raw = torch.sqrt((Wr_v * Wr_v).mean(dim=2).clamp_min(1e-16))
    s_fp16_t = s_raw.clamp_min(FP16_MIN_NORMAL).to(torch.float16)
    s_init = s_fp16_t.float()

    W_tmp = W_work.clone()
    states_nk = np.empty((N, K), dtype=np.uint8)
    Err1 = torch.empty((N, 128), dtype=torch.float32)
    Err1_np = Err1.numpy()

    t_gptq = 0.0
    t_blas = 0.0
    for b in range(nb):
        i1 = b * 128
        i2 = i1 + 128
        W1_c = np.ascontiguousarray(W_tmp[:, i1:i2].numpy(), dtype=np.float32)
        H1_c = np.ascontiguousarray(H_inv_chol_p_np[i1:i2, i1:i2], dtype=np.float32)
        sc_v = np.ascontiguousarray(s_init[:, b].numpy(), dtype=np.float32)
        w_row_buf = make_w_row_block(so_pow, sc_v)

        tg0 = time.perf_counter()
        if is_3s:
            _LIB.gptq_block_tcq64_3s_avx512(
                W1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                H1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sc_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w_row_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                C_use.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                N, 128, K, i1, 4, tb_mode,
                Err1_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                states_nk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        else:
            _LIB.gptq_block_tcq64_v3_avx512(
                W1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                H1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sc_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w_row_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                C_use.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                N, 128, K, i1, 4, tb_mode,
                Err1_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                states_nk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        t_gptq += time.perf_counter() - tg0
        if i2 < K:
            tb0 = time.perf_counter()
            W_tmp[:, i2:].addmm_(Err1, H_inv_chol_p[i1:i2, i2:], beta=1.0, alpha=-1.0)
            t_blas += time.perf_counter() - tb0
    del W_tmp, Err1

    tbcd0 = time.perf_counter()
    d_in_u16 = np.ascontiguousarray(s_fp16_t.numpy().view(np.uint16))
    d_out_u16 = np.empty_like(d_in_u16)
    W_work_np = np.ascontiguousarray(W_work.numpy(), dtype=np.float32)
    rc = _LIB.bcd_scales_tcq64_v3_avx512(
        W_work_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        states_nk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        C_bcd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        H_damped_p_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d_in_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        N, K, n_bcd, 4, _SGEMM_PTR,
        d_out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    assert rc == 0, f"bcd_scales_tcq64_v3_avx512 returned {rc}"
    t_bcd = time.perf_counter() - tbcd0

    n_sub = int(((d_out_u16 & 0x7C00) == 0).sum())
    assert n_sub == 0, f"Found {n_sub} FP16 subnormal scales!"
    d_fp16_p = d_out_u16.view(np.float16)
    assert np.all(np.isfinite(d_fp16_p)) and np.all(d_fp16_p > 0)

    # Unpermute blocks back to original order before packing!
    states_orig = np.empty_like(states_nk)
    d_orig = np.empty_like(d_fp16_p)
    for pos, orig_b in enumerate(perm_blocks):
        states_orig[:, orig_b * 128 : (orig_b + 1) * 128] = states_nk[:, pos * 128 : (pos + 1) * 128]
        d_orig[:, orig_b] = d_fp16_p[:, pos]
    return states_orig, d_orig, n_sub, t_gptq, t_blas, t_bcd


def make_prism_kvs(sign_widths, sign_by_width, weight_names, sign_mode="explicit"):
    kvs = [
        ("prism.hadamard.version", GGUF_TYPE_UINT32, 1),
        ("prism.hadamard.tied_output", GGUF_TYPE_BOOL, False),
        ("prism.hadamard.block_size", GGUF_TYPE_UINT32, 128),
        ("prism.hadamard.transform", GGUF_TYPE_STRING, "normalized-sylvester-walsh-hadamard"),
        ("prism.hadamard.axis", GGUF_TYPE_STRING, "input-last-dimension"),
        ("prism.hadamard.sign_mode", GGUF_TYPE_STRING, sign_mode),
    ]
    sw_bytes = struct.pack(f"<{len(sign_widths)}i", *sign_widths)
    sv_list = np.concatenate([sign_by_width[K].numpy().astype("<i4") for K in sign_widths])
    kvs.append(("prism.hadamard.sign_widths", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, (len(sign_widths), sw_bytes))))
    kvs.append(("prism.hadamard.sign_values", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, (len(sv_list), sv_list.tobytes()))))
    kvs.append(("prism.hadamard.weight_names", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, list(weight_names))))
    kvs.append(("prism.hadamard.gdn_v_grouped", GGUF_TYPE_BOOL, False))
    return kvs


def compute_err_metrics(W_rot: torch.Tensor, W_q_np: np.ndarray, H_rot: torch.Tensor, ref_e_reg: float):
    diff = W_rot - torch.from_numpy(W_q_np)
    mse = float((diff.double() * diff.double()).mean().item())
    err_reg = float((diff * (diff @ H_rot)).double().sum().item())
    relH_reg = err_reg / max(ref_e_reg, 1e-30)
    return mse, relH_reg


def main():
    t_all = time.perf_counter()

    # Load codebooks and verify exact match with Stage 16-0 dev metadata
    cb2 = np.load(UNIV_CB2_PATH)
    c2_i8_t, esc2, _ = quantize_int8_sym(torch.from_numpy(cb2 * np.float32(ALPHA_2BIT)))
    C2_i8 = c2_i8_t.numpy().astype(np.int8)
    esc2_f32 = float(np.float32(esc2))
    C2_use = np.ascontiguousarray(C2_i8.astype(np.float32) * np.float32(esc2_f32), dtype=np.float32)

    cb3s_raw = np.load(UNIV_CB3S_PATH).astype(np.float32) * np.float32(ALPHA_3S)
    esc3s = float(np.max(cb3s_raw)) / 127.0
    C3s_mag_i8 = np.clip(np.round(cb3s_raw / esc3s), 0, 127).astype(np.int8)
    esc3s_f32 = float(np.float32(esc3s))
    C3s_use = np.ascontiguousarray(C3s_mag_i8.astype(np.float32) * np.float32(esc3s_f32), dtype=np.float32)
    C3s_bcd = np.ascontiguousarray(np.concatenate([C3s_use, -C3s_use], axis=0), dtype=np.float32)
    C3s_comb_i8 = np.concatenate([C3s_mag_i8, -C3s_mag_i8], axis=0).astype(np.float32)

    with open(DEV_SUMMARY_JSON) as f:
        dev_meta = json.load(f)["cb3s_meta"]
    assert list(map(int, C3s_mag_i8)) == list(map(int, dev_meta["C_mag_i8"])), "CB3S mismatch vs Stage 16-0!"
    assert int(C3s_mag_i8.min()) >= 0

    print(f"Loaded CB2:  esc2={esc2_f32:.9f} range=[{C2_i8.min()}, {C2_i8.max()}]", flush=True)
    print(f"Loaded CB3S: esc3s={esc3s_f32:.9f} range=[{C3s_mag_i8.min()}, {C3s_mag_i8.max()}] (exact match Stage 16-0)", flush=True)
    print(f"Fisher SHA-256: {sha256_file(FISHER_PT)}", flush=True)

    fisher_all = torch.load(FISHER_PT, map_location="cpu", weights_only=False)
    assert len(fisher_all) == 196

    _v, _a, f16_kvs, f16_tensors, f16_data_start = read_gguf_header(F16_GGUF)
    H128 = make_hadamard_128().float()
    sign_widths = [1536, 8960]
    sign_by_width = {K: deterministic_rademacher(f"qwen2.5_1.5b_width_{K}", K) for K in sign_widths}
    sign_f32 = {K: sign_by_width[K].float() for K in sign_widths}

    tcq2_blobs = {}
    tcq3s_blobs = {}
    weight_names_all = []
    hf_name_map = {}

    per_mat_v3_2 = []
    per_mat_v3_3s = []
    fp64_fallbacks = 0
    subnormals_2 = 0
    subnormals_3s = 0
    tot_gptq2 = tot_blas2 = tot_bcd2 = 0.0
    tot_gptq3 = tot_blas3 = tot_bcd3 = 0.0
    tot_hprep = 0.0
    tot_params = 0

    with safe_open(SAFETENSORS_PATH, framework="pt", device="cpu") as sf:
        for li in range(N_LAYERS):
            lt0 = time.perf_counter()
            H_layer = torch.load(os.path.join(CACHE_DIR, f"H_layer_{li:02d}.pt"), map_location="cpu", weights_only=True)
            l_rh2, l_rh3 = [], []
            for hkey, proj_list in GROUPS:
                H_raw = H_layer[hkey]
                K = H_raw.shape[0]
                th0 = time.perf_counter()
                H_rot, H_inv_chol_p, H_damped_p, perm_blocks, p_cols_t, used_fp64 = prepare_h_v3_ordered(
                    H_raw, H128, sign_f32[K]
                )
                tot_hprep += time.perf_counter() - th0
                if used_fp64:
                    fp64_fallbacks += 1
                H_inv_chol_p_np = np.ascontiguousarray(H_inv_chol_p.numpy(), dtype=np.float32)
                H_damped_p_np = np.ascontiguousarray(H_damped_p.numpy(), dtype=np.float32)
                del H_raw

                for hf_short, hf_sub, gguf_short, _hk in proj_list:
                    hf_name = f"model.layers.{li}.{hf_sub}.weight"
                    gname = f"blk.{li}.{gguf_short}.weight"
                    hf_name_map[gname] = hf_name
                    weight_names_all.append(gname)

                    W = sf.get_tensor(hf_name).float()
                    N, K_w = W.shape
                    assert K_w == K
                    W_rot = rotate_weight(W, H128, sign_f32[K])
                    del W
                    W_work = W_rot[:, p_cols_t].contiguous()
                    n_el = N * K
                    tot_params += n_el
                    ref_e_reg = float((W_rot * (W_rot @ H_rot)).double().sum().item())
                    so_pow = compute_so_pow(fisher_all[gname], GAMMA)

                    # 1) TCQ64-P-v3 (Q1Q2 gamma=0.25, tb4, n_bcd=1)
                    st2, d2, ns2, g2, bl2, bc2 = quantize_one_matrix_v3(
                        W_work, H_inv_chol_p, H_inv_chol_p_np, H_damped_p_np,
                        so_pow, C2_use, C2_use, perm_blocks, is_3s=False,
                    )
                    subnormals_2 += ns2
                    tot_gptq2 += g2; tot_blas2 += bl2; tot_bcd2 += bc2
                    raw2 = pack_tcq64_v3_tensor(st2, d2)
                    tcq2_blobs[gname] = raw2
                    W_q2_np = (d2.astype(np.float32).repeat(128, axis=1) * np.float32(esc2_f32)) * C2_i8.astype(np.float32)[st2]
                    mse2, rh2 = compute_err_metrics(W_rot, W_q2_np, H_rot, ref_e_reg)
                    if (li == 0 and hf_short in ("q_proj", "down_proj")) or (li == 27 and hf_short == "down_proj"):
                        w2_chk = unpack_tcq64_v3_tensor(raw2, K, N, C2_i8, esc2_f32)
                        assert float(np.max(np.abs(w2_chk - W_q2_np))) == 0.0, f"TCQ64-P unpack mismatch on {gname}"
                    del st2, d2, W_q2_np

                    # 2) TCQ64_3S-v3 (Q1Q2 gamma=0.25, tb4, n_bcd=1, sign-separated)
                    st3, d3, ns3, g3, bl3, bc3 = quantize_one_matrix_v3(
                        W_work, H_inv_chol_p, H_inv_chol_p_np, H_damped_p_np,
                        so_pow, C3s_use, C3s_bcd, perm_blocks, is_3s=True,
                    )
                    subnormals_3s += ns3
                    tot_gptq3 += g3; tot_blas3 += bl3; tot_bcd3 += bc3
                    raw3 = pack_tcq64_3s_v3_tensor(st3, d3)
                    tcq3s_blobs[gname] = raw3
                    W_q3_np = (d3.astype(np.float32).repeat(128, axis=1) * np.float32(esc3s_f32)) * C3s_comb_i8[st3]
                    mse3, rh3 = compute_err_metrics(W_rot, W_q3_np, H_rot, ref_e_reg)
                    if (li == 0 and hf_short in ("q_proj", "down_proj")) or (li == 27 and hf_short == "down_proj"):
                        w3_chk = unpack_tcq64_3s_v3_tensor(raw3, K, N, C3s_mag_i8, esc3s_f32)
                        assert float(np.max(np.abs(w3_chk - W_q3_np))) == 0.0, f"TCQ64_3S unpack mismatch on {gname}"
                    del st3, d3, W_q3_np, W_work, W_rot

                    per_mat_v3_2.append({"name": gname, "proj": hf_short, "numel": n_el, "mse": mse2, "relH_reg": rh2})
                    per_mat_v3_3s.append({"name": gname, "proj": hf_short, "numel": n_el, "mse": mse3, "relH_reg": rh3})
                    l_rh2.append(rh2); l_rh3.append(rh3)

                del H_rot, H_inv_chol_p, H_inv_chol_p_np, H_damped_p, H_damped_p_np
                gc.collect()
            del H_layer
            gc.collect()
            print(
                f"Layer {li:02d}/27 ({time.perf_counter()-lt0:.1f}s) | "
                f"relH_reg v3_2b={np.mean(l_rh2):.6f} | v3_3s={np.mean(l_rh3):.6f}",
                flush=True,
            )

    assert len(tcq2_blobs) == 196 and len(tcq3s_blobs) == 196
    assert fp64_fallbacks == 0, f"Unexpected fp64_fallbacks={fp64_fallbacks}"
    assert subnormals_2 == 0 and subnormals_3s == 0

    # Prepare base KVs + non-body raw tensors from f16 GGUF
    base_kvs = []
    for k, t, v in f16_kvs:
        if k in ("general.alignment", "tcq.tail_biting", "tcq.v3_packed", "tcq.sign_sep"):
            continue
        if k == "general.file_type":
            base_kvs.append((k, GGUF_TYPE_UINT32, 32))
        else:
            base_kvs.append((k, t, v))

    nonbody_raw = {}
    token_embd_dims = None
    with open(F16_GGUF, "rb") as ff:
        for t in f16_tensors:
            name = t["name"]
            if name in tcq2_blobs:
                continue
            tt = t["type"]
            assert tt in GGML_SCALAR_BYTES
            numel = 1
            for d in t["dims"]:
                numel *= d
            ff.seek(f16_data_start + t["offset"])
            raw = ff.read(numel * GGML_SCALAR_BYTES[tt])
            assert len(raw) == numel * GGML_SCALAR_BYTES[tt]
            nonbody_raw[name] = (tt, t["dims"], raw)
            if name == "token_embd.weight":
                token_embd_dims = t["dims"]

    def write_tcq_v3_gguf(out_path, blobs_map, type_id, is_3s, protect_q40=None, emb_q40=None):
        protect_set = set(protect_q40.keys()) if protect_q40 else set()
        kept_names = [n for n in weight_names_all if n not in protect_set]
        kvs = list(base_kvs)
        kvs.extend(make_prism_kvs(sign_widths, sign_by_width, kept_names, sign_mode="explicit"))
        kvs.append(("tcq.tail_biting", GGUF_TYPE_BOOL, True))
        kvs.append(("tcq.v3_packed", GGUF_TYPE_BOOL, True))
        if is_3s:
            kvs.append(("tcq.sign_sep", GGUF_TYPE_BOOL, True))
        for name in kept_names:
            if is_3s:
                kvs.append((f"tcq.livro.{name}", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT8, (64, C3s_mag_i8.tobytes()))))
                kvs.append((f"tcq.escala.{name}", GGUF_TYPE_FLOAT32, float(esc3s_f32)))
            else:
                kvs.append((f"tcq.livro.{name}", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT8, (64, C2_i8.tobytes()))))
                kvs.append((f"tcq.escala.{name}", GGUF_TYPE_FLOAT32, float(esc2_f32)))

        tensors_out = []
        for t in f16_tensors:
            name = t["name"]
            dims = t["dims"]
            if name in protect_set:
                tensors_out.append({"name": name, "dims": dims, "type": GGML_TYPE_Q4_0, "data": protect_q40[name]})
            elif name == "token_embd.weight" and emb_q40 is not None:
                tensors_out.append({"name": name, "dims": dims, "type": GGML_TYPE_Q4_0, "data": emb_q40})
            elif name in blobs_map:
                tensors_out.append({"name": name, "dims": dims, "type": type_id, "data": blobs_map[name]})
            else:
                tt, _d, raw = nonbody_raw[name]
                tensors_out.append({"name": name, "dims": dims, "type": tt, "data": raw})

        write_gguf_v3(out_path, kvs, tensors_out, alignment=64)

    print(f"\nWriting {OUT_TCQ2_F16}...", flush=True)
    write_tcq_v3_gguf(OUT_TCQ2_F16, tcq2_blobs, GGML_TYPE_TCQ64, is_3s=False)
    print(f"  {OUT_TCQ2_F16}: {os.path.getsize(OUT_TCQ2_F16):,} B", flush=True)

    K_emb, N_emb = token_embd_dims
    emb_f16 = np.frombuffer(nonbody_raw["token_embd.weight"][2], dtype="<f2").reshape(N_emb, K_emb)
    emb_q40 = pack_q4_0_array(emb_f16)
    emb_q40_stats = verify_q4_0_stats(emb_q40, emb_f16.shape)
    del emb_f16
    protect_q40 = {}
    with safe_open(SAFETENSORS_PATH, framework="pt", device="cpu") as sf:
        for gname in sorted(COMPACT_PROTECT_SET):
            W_np = sf.get_tensor(hf_name_map[gname]).float().numpy()
            protect_q40[gname] = pack_q4_0_array(W_np)
    print(f"Writing {OUT_TCQ2_CMP}...", flush=True)
    write_tcq_v3_gguf(OUT_TCQ2_CMP, tcq2_blobs, GGML_TYPE_TCQ64, is_3s=False, protect_q40=protect_q40, emb_q40=emb_q40)
    print(f"  {OUT_TCQ2_CMP}: {os.path.getsize(OUT_TCQ2_CMP):,} B", flush=True)
    del protect_q40, emb_q40

    print(f"Writing {OUT_TCQ3S_F16}...", flush=True)
    write_tcq_v3_gguf(OUT_TCQ3S_F16, tcq3s_blobs, GGML_TYPE_TCQ64_3, is_3s=True)
    print(f"  {OUT_TCQ3S_F16}: {os.path.getsize(OUT_TCQ3S_F16):,} B", flush=True)

    del tcq2_blobs, tcq3s_blobs, nonbody_raw
    gc.collect()

    def verify_header_and_scales(path, expect_n_tcq, expect_n_q40_body, expect_emb_type, expect_sign_sep):
        _v, align, kvs, tensors, ds = read_gguf_header(path)
        assert align == 64
        kv_map = {k: val for k, _t, val in kvs}
        assert kv_map.get("tcq.tail_biting") is True
        assert kv_map.get("tcq.v3_packed") is True
        assert bool(kv_map.get("tcq.sign_sep", False)) is expect_sign_sep
        tcq_names = {t["name"] for t in tensors if t["type"] in (GGML_TYPE_TCQ64, GGML_TYPE_TCQ64_3)}
        tcq3_names = {t["name"] for t in tensors if t["type"] == GGML_TYPE_TCQ64_3}
        tcq2_names = {t["name"] for t in tensors if t["type"] == GGML_TYPE_TCQ64}
        q40_body = {t["name"] for t in tensors if t["type"] == GGML_TYPE_Q4_0 and t["name"] != "token_embd.weight"}
        emb_t = [t["type"] for t in tensors if t["name"] == "token_embd.weight"][0]
        prism_names = set(kv_map["prism.hadamard.weight_names"][1])
        livro_names = {k[len("tcq.livro."):] for k in kv_map if k.startswith("tcq.livro.")}
        livro_hi_names = {k[len("tcq.livro_hi."):] for k in kv_map if k.startswith("tcq.livro_hi.")}
        escala_names = {k[len("tcq.escala."):] for k in kv_map if k.startswith("tcq.escala.")}
        assert prism_names == tcq_names
        assert livro_names == tcq_names
        assert escala_names == tcq_names
        assert len(livro_hi_names) == 0, f"Unexpected tcq.livro_hi in {path}"
        assert len(tcq_names) == expect_n_tcq
        assert len(q40_body) == expect_n_q40_body
        assert emb_t == expect_emb_type

        # Scan all FP16 scales in TCQ tensors for zero subnormals
        n_sub = 0
        with open(path, "rb") as f:
            for t in tensors:
                tt = t["type"]
                if tt not in (GGML_TYPE_TCQ64, GGML_TYPE_TCQ64_3):
                    continue
                ne = 1
                for d in t["dims"]:
                    ne *= d
                sb_bytes = 3200 if tt == GGML_TYPE_TCQ64_3 else 2176
                d_off = 3072 if tt == GGML_TYPE_TCQ64_3 else 2048
                n_sb_tot = (ne // 64) // 128
                f.seek(ds + t["offset"])
                raw = f.read(n_sb_tot * sb_bytes)
                buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_sb_tot, sb_bytes)
                d_u16 = np.ascontiguousarray(buf[:, d_off : d_off + 128]).view("<u2")
                n_sub += int(((d_u16 & 0x7C00) == 0).sum())
        assert n_sub == 0, f"Found {n_sub} FP16 subnormals in {path}"

        return {
            "path": path,
            "size_bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
            "alignment": align,
            "data_start": ds,
            "n_tensors": len(tensors),
            "n_kvs": len(kvs),
            "n_tcq64_p": len(tcq2_names),
            "n_tcq64_3s": len(tcq3_names),
            "n_q4_0_body": len(q40_body),
            "q4_0_body": sorted(q40_body),
            "token_embd_type": emb_t,
            "tail_biting": True,
            "v3_packed": True,
            "sign_sep": expect_sign_sep,
            "fp16_subnormals": n_sub,
            "kv_leaks": 0,
        }

    v_tcq2_f16 = verify_header_and_scales(OUT_TCQ2_F16, 196, 0, 1, False)
    v_tcq2_cmp = verify_header_and_scales(OUT_TCQ2_CMP, 192, 4, 2, False)
    v_tcq3s_f16 = verify_header_and_scales(OUT_TCQ3S_F16, 196, 0, 1, True)

    def summarize(rows):
        mean_mse = sum(r["mse"] for r in rows) / len(rows)
        pw_mse = sum(r["mse"] * r["numel"] for r in rows) / sum(r["numel"] for r in rows)
        mean_rh = sum(r["relH_reg"] for r in rows) / len(rows)
        pw_rh = sum(r["relH_reg"] * r["numel"] for r in rows) / sum(r["numel"] for r in rows)
        by_proj = {}
        for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            pr = [r for r in rows if r["proj"] == p]
            by_proj[p] = {
                "mean_mse": sum(r["mse"] for r in pr) / len(pr),
                "mean_relH_reg": sum(r["relH_reg"] for r in pr) / len(pr),
            }
        return {
            "mean_mse": mean_mse,
            "param_w_mse": pw_mse,
            "mean_relH_reg": mean_rh,
            "param_w_relH_reg": pw_rh,
            "by_proj": by_proj,
        }

    s3_2 = summarize(per_mat_v3_2)
    s3_3s = summarize(per_mat_v3_3s)
    v24_ref = json.load(open(V24_STATS_JSON))["metrics_196"]

    stats = {
        "config": {
            "beta": BETA, "lam": LAM, "gamma": GAMMA, "block_energy_ordering": True,
            "tb_mode": TB_MODE, "n_bcd": N_BCD, "q3_em": False,
            "alpha_2bit": ALPHA_2BIT, "alpha_3s": ALPHA_3S,
            "esc2": esc2_f32, "esc3s": esc3s_f32,
            "fp64_fallbacks": fp64_fallbacks,
            "subnormals_tcq64_p": subnormals_2,
            "subnormals_tcq64_3s": subnormals_3s,
            "total_body_params": tot_params,
            "fisher_pt_sha256": sha256_file(FISHER_PT),
            "compact_emb_q40_stats": emb_q40_stats,
        },
        "timing_s": {
            "total_wall_s": time.perf_counter() - t_all,
            "h_prep_s": tot_hprep,
            "tcq64_p_gptq_s": tot_gptq2,
            "tcq64_p_blas_s": tot_blas2,
            "tcq64_p_bcd_s": tot_bcd2,
            "tcq64_3s_gptq_s": tot_gptq3,
            "tcq64_3s_blas_s": tot_blas3,
            "tcq64_3s_bcd_s": tot_bcd3,
        },
        "ggufs": {
            "TCQ64-v3-f16emb": v_tcq2_f16,
            "TCQ64-v3-compact": v_tcq2_cmp,
            "TCQ64_3S-v3-f16emb": v_tcq3s_f16,
        },
        "metrics_196": {
            "TCQ64-P-v3": s3_2,
            "TCQ64_3S-v3": s3_3s,
            "ref_TCQ64-v24": v24_ref["TCQ64-v24"],
            "ref_TCQ64_3-v24": v24_ref["TCQ64_3-v24"],
            "ratio_v3_2_vs_v24_relH_reg": s3_2["mean_relH_reg"] / v24_ref["TCQ64-v24"]["mean_relH_reg"],
            "ratio_v3_3s_vs_v24_3_relH_reg": s3_3s["mean_relH_reg"] / v24_ref["TCQ64_3-v24"]["mean_relH_reg"],
        },
        "per_matrix_v3_2": per_mat_v3_2,
        "per_matrix_v3_3s": per_mat_v3_3s,
    }
    os.makedirs(os.path.dirname(STATS_JSON), exist_ok=True)
    with open(STATS_JSON, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n=== SASORI v3.0 QUANTIZATION SUMMARY (196 matrices) ===", flush=True)
    print(f"  TCQ64-P-v3   | mean_mse={s3_2['mean_mse']:.6e} | mean_relH_reg={s3_2['mean_relH_reg']:.6f} "
          f"(vs v24 {v24_ref['TCQ64-v24']['mean_relH_reg']:.6f}: "
          f"{(s3_2['mean_relH_reg']/v24_ref['TCQ64-v24']['mean_relH_reg']-1)*100:+.2f}%)", flush=True)
    print(f"  TCQ64_3S-v3  | mean_mse={s3_3s['mean_mse']:.6e} | mean_relH_reg={s3_3s['mean_relH_reg']:.6f} "
          f"(vs v24_3 {v24_ref['TCQ64_3-v24']['mean_relH_reg']:.6f}: "
          f"{(s3_3s['mean_relH_reg']/v24_ref['TCQ64_3-v24']['mean_relH_reg']-1)*100:+.2f}%)", flush=True)
    print(f"Timing: total={stats['timing_s']['total_wall_s']:.1f}s | h_prep={tot_hprep:.1f}s | "
          f"2b(g={tot_gptq2:.1f} b={tot_blas2:.1f} bcd={tot_bcd2:.1f}) | "
          f"3s(g={tot_gptq3:.1f} b={tot_blas3:.1f} bcd={tot_bcd3:.1f})", flush=True)
    print(f"Saved stats -> {STATS_JSON}", flush=True)


if __name__ == "__main__":
    main()
