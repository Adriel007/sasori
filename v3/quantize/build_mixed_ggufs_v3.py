#!/usr/bin/env python3
"""
Phase 16 Step 1C: Exact Bartlett Fisher-KL MCKP Mixed-Precision Builder for Sasori v3.0.

Computes exact calibration-only additive dkl(M, f) on wiki.train.raw (beta=0.50, lam=0.01)
for all 196 matrices across f in {TCQ64-P-v3 (51), TCQ64_3S-v3 (52), Q4_K (12)},
reusing locked results/v2_4_final/fisher_sout_196.pt (read-only).

Solves exact byte-knapsack DP (UNIT=6144) iteratively enforcing exact locked byte ceilings:
  - results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-f16emb.gguf  <= 870,112,448 B
  - results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-compact.gguf <= 563,809,472 B
  - results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-f16emb.gguf  <= 951,612,608 B
  - results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-compact.gguf <= 676,304,576 B

Emits tcq.tail_biting=true, tcq.v3_packed=true, and (when n_tcq3 > 0) tcq.sign_sep=true
with NO tcq.livro_hi.* keys!

STRICT BLINDNESS: NEVER opens any blind corpus, wiki.valid.raw, or wiki.test.raw.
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
for p in (V3_DIR, V24_DIR, PTQ_LAB):
    if p not in sys.path:
        sys.path.insert(0, p)

from ptq_core import make_hadamard_128, deterministic_rademacher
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
    unpack_tcq64_v3_tensor,
    unpack_tcq64_3s_v3_tensor,
    read_gguf_header,
    write_gguf_v3,
)
from tcq64_gguf_io import _SCALAR_FMT

GGML_TYPE_F16 = 1
GGML_TYPE_Q4_K = 12
GGML_SCALAR_BYTES = {0: 4, 1: 2, 30: 2}
QK_K = 256
Q4_K_BLOCK_BYTES = 144

BETA = 0.50
LAM = 0.01
N_LAYERS = 28

MODEL_DIR = os.path.join(ROOT, "models/qwen2.5-1.5b")
SAFETENSORS_PATH = os.path.join(MODEL_DIR, "model.safetensors")
CACHE_DIR = os.path.join(V21_DIR, "cache")
F16_GGUF = os.path.join(V21_DIR, "qwen2.5-1.5b-f16.gguf")
TCQ2_GGUF = os.path.join(V3_DIR, "qwen2.5-1.5b-TCQ64-v3-f16emb.gguf")
TCQ3S_GGUF = os.path.join(V3_DIR, "qwen2.5-1.5b-TCQ64_3S-v3-f16emb.gguf")
Q4K_DIR = os.path.join(ROOT, "results/v2_2_sprint/lever2b_mixed/ggufs")
Q4K_F16EMB_PATH = os.path.join(Q4K_DIR, "qwen2.5-1.5b-Q4_K-pure-imat32c-f16emb.gguf")
Q4K_DEFAULT_PATH = os.path.join(Q4K_DIR, "qwen2.5-1.5b-Q4_K-pure-imat32c-default.gguf")
LIBGGML_BASE = os.path.join(ROOT, "llama_sasori_v3/build/bin/libggml-base.so")
FISHER_PT = os.path.join(ROOT, "results/v2_4_final/fisher_sout_196.pt")

OUT_DIR = os.path.join(ROOT, "results/v3_0_final")
GGUF_OUT_DIR = os.path.join(OUT_DIR, "ggufs")
os.makedirs(GGUF_OUT_DIR, exist_ok=True)
SENS_JSON = os.path.join(OUT_DIR, "mix_v3_sensitivity_196.json")
ALLOC_JSON = os.path.join(OUT_DIR, "mix_v3_allocation_summary.json")

PROJS = [
    ("q_proj",    "self_attn.q_proj", "attn_q",      "attn_in"),
    ("k_proj",    "self_attn.k_proj", "attn_k",      "attn_in"),
    ("v_proj",    "self_attn.v_proj", "attn_v",      "attn_in"),
    ("o_proj",    "self_attn.o_proj", "attn_output", "o_in"),
    ("gate_proj", "mlp.gate_proj",    "ffn_gate",    "mlp_in"),
    ("up_proj",   "mlp.up_proj",      "ffn_up",      "mlp_in"),
    ("down_proj", "mlp.down_proj",    "ffn_down",    "down_in"),
]

TARGETS = [
    ("TCQ64-v3-mix242-f16emb",  "qwen2.5-1.5b-TCQ64-v3-mix242-f16emb.gguf",  870112448, "f16"),
    ("TCQ64-v3-mix242-compact", "qwen2.5-1.5b-TCQ64-v3-mix242-compact.gguf", 563809472, "q4_k"),
    ("TCQ64-v3-mix292-f16emb",  "qwen2.5-1.5b-TCQ64-v3-mix292-f16emb.gguf",  951612608, "f16"),
    ("TCQ64-v3-mix292-compact", "qwen2.5-1.5b-TCQ64-v3-mix292-compact.gguf", 676304576, "q4_k"),
]

BODY_2D_PARAMS = 1310195712

_ggml = ctypes.CDLL(LIBGGML_BASE)
_ggml.dequantize_row_q4_K.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
_ggml.dequantize_row_q4_K.restype = None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dequantize_q4_k_matrix(raw: bytes, N: int, K: int) -> np.ndarray:
    assert K % QK_K == 0
    row_bytes = (K // QK_K) * Q4_K_BLOCK_BYTES
    expected = N * row_bytes
    assert len(raw) == expected
    out = np.empty((N, K), dtype=np.float32)
    raw_buf = ctypes.create_string_buffer(raw, expected)
    base_addr = ctypes.addressof(raw_buf)
    for r in range(N):
        _ggml.dequantize_row_q4_K(
            ctypes.c_void_p(base_addr + r * row_bytes),
            out[r].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(K),
        )
    return out


def unrotate_weight(W_rot_np: np.ndarray, H128: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    N, K = W_rot_np.shape
    nb = K // 128
    Wr = torch.from_numpy(W_rot_np).view(N, nb, 128)
    return (Wr @ H128).reshape(N, K) * signs.unsqueeze(0)


def compute_h_reg_unrotated(H_train: torch.Tensor) -> torch.Tensor:
    d_diag = torch.diagonal(H_train).float().clone()
    d_diag[d_diag == 0] = 1.0
    mean_d = max(float(d_diag.mean().item()), 1e-12)
    damp = LAM * mean_d
    H_reg = H_train.float().clone().mul_(1.0 - BETA)
    torch.diagonal(H_reg).copy_(d_diag + damp)
    return H_reg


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


def build_v3_kvs(base_kvs, choices_map, tcq2_meta, tcq3_meta, sign_widths, sign_by_width, weight_names_all):
    kept_names = [n for n in weight_names_all if choices_map[n] in (0, 1)]
    has_tcq3 = any(choices_map[n] == 1 for n in kept_names)
    kvs = list(base_kvs)
    kvs.extend(make_prism_kvs(sign_widths, sign_by_width, kept_names, sign_mode="explicit"))
    kvs.append(("tcq.tail_biting", GGUF_TYPE_BOOL, True))
    kvs.append(("tcq.v3_packed", GGUF_TYPE_BOOL, True))
    if has_tcq3:
        kvs.append(("tcq.sign_sep", GGUF_TYPE_BOOL, True))
    for name in kept_names:
        if choices_map[name] == 0:
            c_bytes, esc = tcq2_meta[name]
        else:
            c_bytes, esc = tcq3_meta[name]
        kvs.append((f"tcq.livro.{name}", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT8, (64, c_bytes))))
        kvs.append((f"tcq.escala.{name}", GGUF_TYPE_FLOAT32, float(esc)))
    return kvs


def compute_exact_gguf_size(base_kvs, f16_tensors, choices_map, tcq2_blobs, tcq3_blobs, q4k_blobs,
                            tcq2_meta, tcq3_meta, emb_len, sign_widths, sign_by_width,
                            weight_names_all, alignment=64):
    kvs = build_v3_kvs(base_kvs, choices_map, tcq2_meta, tcq3_meta, sign_widths, sign_by_width, weight_names_all)
    clean_kvs = [(k, t, v) for (k, t, v) in kvs if k != "general.alignment"]
    clean_kvs.append(("general.alignment", GGUF_TYPE_UINT32, int(alignment)))

    hdr = 4 + 4 + 8 + 8
    for key, vtype, val in clean_kvs:
        hdr += 8 + len(key.encode("utf-8")) + 4
        if vtype == GGUF_TYPE_STRING:
            hdr += 8 + len(val.encode("utf-8"))
        elif vtype == GGUF_TYPE_ARRAY:
            etype, payload = val
            hdr += 4 + 8
            if etype == GGUF_TYPE_STRING:
                for s in payload:
                    hdr += 8 + len(s.encode("utf-8"))
            else:
                _cnt, raw_arr = payload
                hdr += len(raw_arr)
        else:
            hdr += _SCALAR_FMT[vtype][1]

    data_bytes = 0
    for t in f16_tensors:
        name = t["name"]
        dims = t["dims"]
        hdr += 8 + len(name.encode("utf-8")) + 4 + 8 * len(dims) + 4 + 8
        if name in choices_map:
            ch = choices_map[name]
            nbytes = len(tcq2_blobs[name]) if ch == 0 else (len(tcq3_blobs[name]) if ch == 1 else len(q4k_blobs[name]))
        elif name == "token_embd.weight":
            nbytes = emb_len
        else:
            numel = 1
            for d in dims:
                numel *= int(d)
            nbytes = numel * GGML_SCALAR_BYTES[t["type"]]
        rem = nbytes % alignment
        data_bytes += nbytes + (alignment - rem if rem else 0)

    data_start = ((hdr + alignment - 1) // alignment) * alignment
    return data_start + data_bytes


def solve_mckp_exact_dp(items, capacity_bytes):
    UNIT = 6144
    n = len(items)
    cap_u = int(capacity_bytes // UNIT)
    assert cap_u >= 0

    w1 = np.array([int(it["dw1_bytes"]) // UNIT for it in items], dtype=np.int64)
    w2 = np.array([int(it["dw2_bytes"]) // UNIT for it in items], dtype=np.int64)
    assert all(int(it["dw1_bytes"]) % UNIT == 0 and int(it["dw2_bytes"]) % UNIT == 0 for it in items)

    v1 = np.array([it["dkl_tcq64_p"] - it["dkl_tcq64_3s"] for it in items], dtype=np.float64)
    v2 = np.array([it["dkl_tcq64_p"] - it["dkl_q4k"] for it in items], dtype=np.float64)

    dp = np.full(cap_u + 1, 0.0, dtype=np.float64)
    choices = np.zeros((n, cap_u + 1), dtype=np.uint8)

    for i in range(n):
        wi1, wi2 = int(w1[i]), int(w2[i])
        vi1, vi2 = float(v1[i]), float(v2[i])
        new_dp = dp.copy()
        ch_row = np.zeros(cap_u + 1, dtype=np.uint8)

        if wi1 <= cap_u and vi1 > 0.0:
            cand1 = dp[:cap_u + 1 - wi1] + vi1
            better1 = cand1 > new_dp[wi1:]
            new_dp[wi1:][better1] = cand1[better1]
            ch_row[wi1:][better1] = 1

        if wi2 <= cap_u and vi2 > 0.0:
            cand2 = dp[:cap_u + 1 - wi2] + vi2
            better2 = cand2 > new_dp[wi2:]
            new_dp[wi2:][better2] = cand2[better2]
            ch_row[wi2:][better2] = 2

        dp = new_dp
        choices[i] = ch_row

    c = cap_u
    assign = [0] * n
    for i in range(n - 1, -1, -1):
        ch = int(choices[i, c])
        assign[i] = ch
        if ch == 1:
            c -= int(w1[i])
        elif ch == 2:
            c -= int(w2[i])

    # LP convex-hull upper bound check
    segs = []
    for i in range(n):
        pts = [(0.0, 0.0)]
        if v1[i] > 0:
            pts.append((float(w1[i] * UNIT), float(v1[i])))
        if v2[i] > 0:
            pts.append((float(w2[i] * UNIT), float(v2[i])))
        pts.sort(key=lambda x: (x[0], -x[1]))
        hull = []
        for x, y in pts:
            if hull and y <= hull[-1][1]:
                continue
            while len(hull) >= 2:
                x0, y0 = hull[-2]
                x1, y1 = hull[-1]
                if (y1 - y0) * (x - x1) <= (y - y1) * (x1 - x0):
                    hull.pop()
                else:
                    break
            hull.append((x, y))
        for j in range(1, len(hull)):
            dw = hull[j][0] - hull[j - 1][0]
            dv = hull[j][1] - hull[j - 1][1]
            segs.append((dv / dw, dw, dv))
    segs.sort(key=lambda s: s[0], reverse=True)
    rem = float(capacity_bytes)
    lp_val = 0.0
    for slope, dw, dv in segs:
        if rem <= 0:
            break
        take = min(dw, rem)
        lp_val += slope * take
        rem -= take

    opt_val = float(dp[cap_u])
    return assign, opt_val, lp_val, lp_val - opt_val


def check_subnormals_tcq(raw: bytes, is_3s: bool) -> int:
    sb = 3200 if is_3s else 2176
    d_off = 3072 if is_3s else 2048
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(-1, sb)
    d_u16 = np.ascontiguousarray(buf[:, d_off : d_off + 128]).view("<u2")
    return int(((d_u16 & 0x7C00) == 0).sum())


def write_mixed_gguf(out_path, base_kvs, f16_tensors, nonbody_raw, choices_map, tcq2_blobs, tcq3_blobs,
                     q4k_blobs, tcq2_meta, tcq3_meta, emb_type, emb_raw, sign_widths, sign_by_width,
                     weight_names_all):
    kvs = build_v3_kvs(base_kvs, choices_map, tcq2_meta, tcq3_meta, sign_widths, sign_by_width, weight_names_all)
    tdicts = []
    for t in f16_tensors:
        name = t["name"]
        dims = t["dims"]
        if name in choices_map:
            ch = choices_map[name]
            if ch == 0:
                tdicts.append({"name": name, "dims": dims, "type": GGML_TYPE_TCQ64, "data": tcq2_blobs[name]})
            elif ch == 1:
                tdicts.append({"name": name, "dims": dims, "type": GGML_TYPE_TCQ64_3, "data": tcq3_blobs[name]})
            else:
                tdicts.append({"name": name, "dims": dims, "type": GGML_TYPE_Q4_K, "data": q4k_blobs[name]})
        elif name == "token_embd.weight":
            tdicts.append({"name": name, "dims": dims, "type": emb_type, "data": emb_raw})
        else:
            tt, _d, raw = nonbody_raw[name]
            tdicts.append({"name": name, "dims": dims, "type": tt, "data": raw})
    write_gguf_v3(out_path, kvs, tdicts, alignment=64)


def verify_written_mix(path: str, ceiling: int, expect_emb_type: int):
    _v, align, kvs, tensors, ds = read_gguf_header(path)
    sz = os.path.getsize(path)
    assert align == 64
    assert sz <= ceiling, f"{path} size {sz} > ceiling {ceiling}"
    kv_map = {k: val for k, _t, val in kvs}
    assert kv_map.get("tcq.tail_biting") is True
    assert kv_map.get("tcq.v3_packed") is True

    tcq2_names = {t["name"] for t in tensors if t["type"] == GGML_TYPE_TCQ64}
    tcq3_names = {t["name"] for t in tensors if t["type"] == GGML_TYPE_TCQ64_3}
    q4k_body = {t["name"] for t in tensors if t["type"] == GGML_TYPE_Q4_K and t["name"] != "token_embd.weight"}
    tcq_union = tcq2_names | tcq3_names
    assert len(tcq2_names) + len(tcq3_names) + len(q4k_body) == 196
    assert bool(kv_map.get("tcq.sign_sep", False)) == (len(tcq3_names) > 0)
    emb_t = [t["type"] for t in tensors if t["name"] == "token_embd.weight"][0]
    assert emb_t == expect_emb_type

    prism_names = set(kv_map["prism.hadamard.weight_names"][1])
    livro_names = {k[len("tcq.livro."):] for k in kv_map if k.startswith("tcq.livro.")}
    livro_hi_names = {k[len("tcq.livro_hi."):] for k in kv_map if k.startswith("tcq.livro_hi.")}
    escala_names = {k[len("tcq.escala."):] for k in kv_map if k.startswith("tcq.escala.")}
    assert prism_names == tcq_union
    assert livro_names == tcq_union
    assert escala_names == tcq_union
    assert len(livro_hi_names) == 0, f"Unexpected tcq.livro_hi.* in {path}"

    n_sub = 0
    with open(path, "rb") as f:
        for t in tensors:
            if t["type"] in (GGML_TYPE_TCQ64, GGML_TYPE_TCQ64_3):
                numel = 1
                for d in t["dims"]:
                    numel *= int(d)
                is3 = (t["type"] == GGML_TYPE_TCQ64_3)
                nb = (numel // 128) * (50 if is3 else 34)
                f.seek(ds + t["offset"])
                raw = f.read(nb)
                n_sub += check_subnormals_tcq(raw, is3)
    assert n_sub == 0, f"Found {n_sub} FP16 subnormals in {path}"

    by_proj = {p: {"tcq64_p": 0, "tcq64_3s": 0, "q4_k": 0} for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}
    g2p = {"attn_q": "q_proj", "attn_k": "k_proj", "attn_v": "v_proj", "attn_output": "o_proj",
           "ffn_gate": "gate_proj", "ffn_up": "up_proj", "ffn_down": "down_proj"}
    for n in tcq2_names:
        by_proj[g2p[n.split(".")[2]]]["tcq64_p"] += 1
    for n in tcq3_names:
        by_proj[g2p[n.split(".")[2]]]["tcq64_3s"] += 1
    for n in q4k_body:
        by_proj[g2p[n.split(".")[2]]]["q4_k"] += 1

    return {
        "path": path,
        "size_bytes": sz,
        "ceiling_bytes": ceiling,
        "headroom_bytes": ceiling - sz,
        "sha256": sha256_file(path),
        "alignment": align,
        "n_tcq64_p": len(tcq2_names),
        "n_tcq64_3s": len(tcq3_names),
        "n_q4_k": len(q4k_body),
        "token_embd_type": emb_t,
        "by_proj": by_proj,
        "tail_biting": True,
        "v3_packed": True,
        "sign_sep": len(tcq3_names) > 0,
        "kv_leaks": 0,
        "subnormal_scales": 0,
    }


def main():
    t_all = time.perf_counter()

    # Reuse locked Phase 14 Fisher s_out
    sout = torch.load(FISHER_PT, map_location="cpu", weights_only=True)
    assert len(sout) == 196 and all(torch.isfinite(v).all().item() and (v >= 0).all().item() for v in sout.values())
    print(f"Reusing locked {FISHER_PT} (sha256={sha256_file(FISHER_PT)})", flush=True)

    _v, _a, f16_kvs, f16_tensors, f16_ds = read_gguf_header(F16_GGUF)
    _v, _a, t2_kvs, t2_tensors, t2_ds = read_gguf_header(TCQ2_GGUF)
    _v, _a, t3_kvs, t3_tensors, t3_ds = read_gguf_header(TCQ3S_GGUF)
    _v, _a, qk_kvs, qk_tensors, qk_ds = read_gguf_header(Q4K_F16EMB_PATH)
    _v, _a, qd_kvs, qd_tensors, qd_ds = read_gguf_header(Q4K_DEFAULT_PATH)

    t2_kv_map = {k: val for k, _t, val in t2_kvs}
    t3_kv_map = {k: val for k, _t, val in t3_kvs}
    t2_tmap = {t["name"]: t for t in t2_tensors}
    t3_tmap = {t["name"]: t for t in t3_tensors}
    qk_tmap = {t["name"]: t for t in qk_tensors}
    qd_tmap = {t["name"]: t for t in qd_tensors}

    H128 = make_hadamard_128().float()
    sign_widths = [1536, 8960]
    sign_by_width = {K: deterministic_rademacher(f"qwen2.5_1.5b_width_{K}", K) for K in sign_widths}
    sign_f32 = {K: sign_by_width[K].float() for K in sign_widths}

    print("\nComputing additive per-matrix Fisher-KL dkl(M, f) for 196 matrices (Sasori v3.0)...", flush=True)
    tcq2_blobs, tcq3_blobs, q4k_blobs = {}, {}, {}
    tcq2_meta, tcq3_meta = {}, {}
    weight_names_all = []
    items = []

    with (
        safe_open(SAFETENSORS_PATH, framework="pt", device="cpu") as sf,
        open(TCQ2_GGUF, "rb") as ft2,
        open(TCQ3S_GGUF, "rb") as ft3,
        open(Q4K_F16EMB_PATH, "rb") as fqk,
    ):
        for li in range(N_LAYERS):
            lt0 = time.perf_counter()
            H_layer = torch.load(os.path.join(CACHE_DIR, f"H_layer_{li:02d}.pt"), map_location="cpu", weights_only=True)
            H_reg_cache = {hk: compute_h_reg_unrotated(H_layer[hk]) for hk in ("attn_in", "o_in", "mlp_in", "down_in")}
            del H_layer

            for hf_short, hf_sub, gguf_short, hkey in PROJS:
                gname = f"blk.{li}.{gguf_short}.weight"
                hf_name = f"model.layers.{li}.{hf_sub}.weight"
                weight_names_all.append(gname)

                W = sf.get_tensor(hf_name).float()
                N, K = W.shape
                n_el = N * K
                H_reg = H_reg_cache[hkey]
                s_vec = sout[gname]
                assert s_vec.shape == (N,)

                # TCQ64-P-v3
                nb2 = (n_el // 128) * 34
                ft2.seek(t2_ds + t2_tmap[gname]["offset"])
                raw2 = ft2.read(nb2)
                c2_bytes = t2_kv_map[f"tcq.livro.{gname}"][1][1]
                esc2 = float(t2_kv_map[f"tcq.escala.{gname}"])
                tcq2_blobs[gname] = raw2
                tcq2_meta[gname] = (c2_bytes, esc2)
                w2_rot = unpack_tcq64_v3_tensor(raw2, K, N, np.frombuffer(c2_bytes, dtype=np.int8), esc2)
                w2 = unrotate_weight(w2_rot, H128, sign_f32[K])
                dw2 = w2 - W
                row2 = (dw2 * (dw2 @ H_reg)).double().sum(dim=1)
                dkl2 = 0.5 * float((s_vec * row2).sum().item())
                del w2_rot, w2, dw2, row2

                # TCQ64_3S-v3
                nb3 = (n_el // 128) * 50
                ft3.seek(t3_ds + t3_tmap[gname]["offset"])
                raw3 = ft3.read(nb3)
                c3_bytes = t3_kv_map[f"tcq.livro.{gname}"][1][1]
                esc3 = float(t3_kv_map[f"tcq.escala.{gname}"])
                tcq3_blobs[gname] = raw3
                tcq3_meta[gname] = (c3_bytes, esc3)
                w3_rot = unpack_tcq64_3s_v3_tensor(raw3, K, N, np.frombuffer(c3_bytes, dtype=np.int8), esc3)
                w3 = unrotate_weight(w3_rot, H128, sign_f32[K])
                dw3 = w3 - W
                row3 = (dw3 * (dw3 @ H_reg)).double().sum(dim=1)
                dkl3 = 0.5 * float((s_vec * row3).sum().item())
                del w3_rot, w3, dw3, row3

                # Q4_K (unrotated)
                nbq = (n_el // QK_K) * Q4_K_BLOCK_BYTES
                fqk.seek(qk_ds + qk_tmap[gname]["offset"])
                rawq = fqk.read(nbq)
                q4k_blobs[gname] = rawq
                wq_np = dequantize_q4_k_matrix(rawq, N, K)
                dwq = torch.from_numpy(wq_np) - W
                rowq = (dwq * (dwq @ H_reg)).double().sum(dim=1)
                dklq = 0.5 * float((s_vec * rowq).sum().item())
                del wq_np, dwq, rowq, W

                items.append({
                    "name": gname,
                    "layer": li,
                    "proj": hf_short,
                    "N": N,
                    "K": K,
                    "numel": n_el,
                    "b_tcq64_p": nb2,
                    "b_tcq64_3s": nb3,
                    "b_q4k": nbq,
                    "dw1_bytes": nb3 - nb2,
                    "dw2_bytes": nbq - nb2,
                    "dkl_tcq64_p": dkl2,
                    "dkl_tcq64_3s": dkl3,
                    "dkl_q4k": dklq,
                    "gain3_per_mb": (dkl2 - dkl3) / ((nb3 - nb2) / 1e6),
                    "gainq_per_mb": (dkl2 - dklq) / ((nbq - nb2) / 1e6),
                    "sout_mean": float(s_vec.mean().item()),
                })

            del H_reg_cache
            gc.collect()
            print(f"  Layer {li:02d}/27 dkl done ({time.perf_counter()-lt0:.1f}s)", flush=True)

    n_mono = sum(1 for it in items if it["dkl_q4k"] < it["dkl_tcq64_3s"] < it["dkl_tcq64_p"])
    by_proj_dkl = {}
    print("\n=== Per-Projection Mean Additive Fisher-KL dkl(M, f) [Sasori v3.0] ===", flush=True)
    for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        pr = [it for it in items if it["proj"] == p]
        m2 = sum(it["dkl_tcq64_p"] for it in pr) / len(pr)
        m3 = sum(it["dkl_tcq64_3s"] for it in pr) / len(pr)
        mq = sum(it["dkl_q4k"] for it in pr) / len(pr)
        by_proj_dkl[p] = {"TCQ64-P-v3": m2, "TCQ64_3S-v3": m3, "Q4_K": mq}
        print(f"  {p:10s} | TCQ64-P-v3={m2:.6f} | TCQ64_3S-v3={m3:.6f} ({m3/m2:.3f}x) | Q4_K={mq:.6f} ({mq/m2:.3f}x)", flush=True)
    tot2 = sum(it["dkl_tcq64_p"] for it in items)
    tot3 = sum(it["dkl_tcq64_3s"] for it in items)
    totq = sum(it["dkl_q4k"] for it in items)
    print(f"  TOTAL(196) | TCQ64-P-v3={tot2:.6f} | TCQ64_3S-v3={tot3:.6f} ({tot3/tot2:.3f}x) | Q4_K={totq:.6f} ({totq/tot2:.3f}x)", flush=True)
    print(f"  Monotonic dkl(Q4_K) < dkl(TCQ64_3S) < dkl(TCQ64-P): {n_mono}/196 ({100*n_mono/196:.1f}%)", flush=True)

    with open(SENS_JSON, "w") as f:
        json.dump({
            "formula": "dkl(M, f) = 0.5 * sum_r s_out[M][r] * ((W_f[r]-W[r]) @ H_reg @ (W_f[r]-W[r]).T)",
            "beta": BETA, "lam": LAM, "calib_source": "wiki.train.raw 32x512 stride=153",
            "fisher_pt_sha256": sha256_file(FISHER_PT),
            "monotonic_q4k_lt_tcq3s_lt_tcq2p": n_mono,
            "total_dkl": {"TCQ64-P-v3": tot2, "TCQ64_3S-v3": tot3, "Q4_K": totq},
            "by_proj_mean_dkl": by_proj_dkl,
            "items": items,
        }, f, indent=2)
    print(f"Saved {SENS_JSON}", flush=True)

    base_kvs = []
    for k, t, v in f16_kvs:
        if k in ("general.alignment", "tcq.tail_biting", "tcq.v3_packed", "tcq.sign_sep"):
            continue
        if k == "general.file_type":
            base_kvs.append((k, GGUF_TYPE_UINT32, 32))
        else:
            base_kvs.append((k, t, v))

    nonbody_raw = {}
    with open(F16_GGUF, "rb") as ff:
        for t in f16_tensors:
            name = t["name"]
            if name in tcq2_blobs:
                continue
            tt = t["type"]
            numel = 1
            for d in t["dims"]:
                numel *= int(d)
            ff.seek(f16_ds + t["offset"])
            raw = ff.read(numel * GGML_SCALAR_BYTES[tt])
            nonbody_raw[name] = (tt, t["dims"], raw)

    emb_f16_raw = nonbody_raw["token_embd.weight"][2]
    emb_q4k_info = qd_tmap["token_embd.weight"]
    emb_q4k_numel = 1
    for d in emb_q4k_info["dims"]:
        emb_q4k_numel *= int(d)
    assert emb_q4k_info["type"] == GGML_TYPE_Q4_K
    with open(Q4K_DEFAULT_PATH, "rb") as fqd:
        fqd.seek(qd_ds + emb_q4k_info["offset"])
        emb_q4k_raw = fqd.read((emb_q4k_numel // QK_K) * Q4_K_BLOCK_BYTES)

    print("\nSolving exact MCKP DP (UNIT=6144) under the 4 locked byte ceilings...", flush=True)
    alloc_summary = {}
    for label, fname, ceiling, emb_mode in TARGETS:
        emb_type = GGML_TYPE_F16 if emb_mode == "f16" else GGML_TYPE_Q4_K
        emb_raw = emb_f16_raw if emb_mode == "f16" else emb_q4k_raw
        all_zero = {n: 0 for n in weight_names_all}
        base_sz = compute_exact_gguf_size(
            base_kvs, f16_tensors, all_zero, tcq2_blobs, tcq3_blobs, q4k_blobs,
            tcq2_meta, tcq3_meta, len(emb_raw), sign_widths, sign_by_width, weight_names_all,
        )
        cap_bytes = ceiling - base_sz
        while True:
            assign, opt_gain, lp_gain, lp_gap = solve_mckp_exact_dp(items, cap_bytes)
            cmap = {items[i]["name"]: assign[i] for i in range(len(items))}
            est_sz = compute_exact_gguf_size(
                base_kvs, f16_tensors, cmap, tcq2_blobs, tcq3_blobs, q4k_blobs,
                tcq2_meta, tcq3_meta, len(emb_raw), sign_widths, sign_by_width, weight_names_all,
            )
            if est_sz <= ceiling:
                break
            over = est_sz - ceiling
            cap_bytes -= ((over + 6143) // 6144) * 6144

        out_path = os.path.join(GGUF_OUT_DIR, fname)
        write_mixed_gguf(
            out_path, base_kvs, f16_tensors, nonbody_raw, cmap, tcq2_blobs, tcq3_blobs,
            q4k_blobs, tcq2_meta, tcq3_meta, emb_type, emb_raw, sign_widths, sign_by_width, weight_names_all,
        )
        ver = verify_written_mix(out_path, ceiling, emb_type)
        assert ver["size_bytes"] == est_sz, f"Size estimator mismatch: {ver['size_bytes']} != {est_sz}"

        dkl_mix = sum(
            items[i]["dkl_tcq64_p"] if assign[i] == 0 else (items[i]["dkl_tcq64_3s"] if assign[i] == 1 else items[i]["dkl_q4k"])
            for i in range(len(items))
        )
        body_bytes = sum(
            items[i]["b_tcq64_p"] if assign[i] == 0 else (items[i]["b_tcq64_3s"] if assign[i] == 1 else items[i]["b_q4k"])
            for i in range(len(items))
        )
        ver["body_bytes"] = body_bytes
        ver["body_bpw"] = 8.0 * body_bytes / BODY_2D_PARAMS
        ver["dkl_total"] = dkl_mix
        ver["dkl_vs_pure_tcq64_p"] = dkl_mix / tot2
        ver["mckp_opt_gain"] = opt_gain
        ver["mckp_lp_upper_bound"] = lp_gain
        ver["mckp_lp_gap"] = lp_gap
        ver["mckp_cap_bytes_used"] = cap_bytes
        ver["selected_tcq64_3s"] = [items[i]["name"] for i in range(len(items)) if assign[i] == 1]
        ver["selected_q4k"] = [items[i]["name"] for i in range(len(items)) if assign[i] == 2]
        alloc_summary[label] = ver

        print(
            f"  {label:26s} | {ver['size_bytes']:,} <= {ceiling:,} (headroom={ver['headroom_bytes']:,} B) | "
            f"2P={ver['n_tcq64_p']} 3S={ver['n_tcq64_3s']} Q4K={ver['n_q4_k']} | "
            f"body={ver['body_bpw']:.3f} bpw | dkl={dkl_mix:.4f} ({dkl_mix/tot2:.3f}x 2P) | "
            f"LP_gap={lp_gap:.2e}",
            flush=True,
        )

    with open(ALLOC_JSON, "w") as f:
        json.dump(alloc_summary, f, indent=2)
    print(f"\nSaved {ALLOC_JSON} in {time.perf_counter()-t_all:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
