from __future__ import annotations

import importlib.util
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sasori.rotate import _factor_pow2, _kron_signs, _small_ortho, apply_hadamard_kron  

_LLAMA_CPP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama-cpp")

def _load_patcher(name: str):
    path = os.path.join(_LLAMA_CPP, f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

CUDA_PATCHER = _load_patcher("add_hadamard_kron_cuda")
CPU_PATCHER = _load_patcher("add_hadamard_kron")

def _cuda_kernel_sim(x_row, signs, inn, p, r, inv_sqrt_p, transpose, nthreads, M, trace=None):
    sh = [0.0] * inn
    y = [0.0] * inn

    for tid in range(nthreads):
        for i in range(tid, inn, nthreads):
            sh[i] = x_row[i] if transpose else x_row[i] * signs[i]

    npairs = (p >> 1) * r
    length = 1
    while length < p:
        written = []
        for tid in range(nthreads):
            for t in range(tid, npairs, nthreads):
                rr = t % r
                k = t // r
                i = (k // length) * (length << 1) + (k % length)
                ia = i * r + rr
                ib = (i + length) * r + rr
                a, b = sh[ia], sh[ib]
                sh[ia] = a + b
                sh[ib] = a - b
                written.append((tid, ia, ib))
        if trace is not None:
            trace.append((length, written))
        length <<= 1

    for tid in range(nthreads):
        if r == 1:
            for pp in range(tid, p, nthreads):
                y[pp] = sh[pp] * inv_sqrt_p * signs[pp] if transpose else sh[pp] * inv_sqrt_p
        else:
            for pp in range(tid, p, nthreads):
                base = pp * r
                buf = [sh[base + rr] for rr in range(r)]
                for cc in range(r):
                    acc = 0.0
                    if transpose:
                        for rr in range(r):
                            acc += buf[rr] * M[rr][cc]
                        y[base + cc] = acc * inv_sqrt_p * signs[base + cc]
                    else:
                        for rr in range(r):
                            acc += buf[rr] * M[cc][rr]
                        y[base + cc] = acc * inv_sqrt_p
    return y

CASES = [(64, 1), (768, 3), (96, 3), (112, 7), (224, 7), (2048, 1)]
WIDTHS = [32, 64, 128, 256]

@pytest.mark.parametrize("inn,expected_r", CASES)
@pytest.mark.parametrize("transpose", [True, False])
def test_cuda_sim_matches_oracle(inn, expected_r, transpose):
    p, r = _factor_pow2(inn)
    assert r == expected_r, f"inn={inn} factored to r={r}, expected {expected_r}"

    seed = 7
    torch.manual_seed(0)
    x = torch.randn(inn, dtype=torch.float32)
    signs = _kron_signs(inn, seed, "cpu").to(torch.float32)
    M = _small_ortho(r, "cpu", torch.float32).tolist()
    inv_sqrt_p = 1.0 / math.sqrt(p)

    got = _cuda_kernel_sim(x.tolist(), signs.tolist(), inn, p, r, inv_sqrt_p,
                           transpose, nthreads=128, M=M)
    want = apply_hadamard_kron(x, inn, seed, transpose=transpose)

    torch.testing.assert_close(torch.tensor(got, dtype=torch.float32), want, rtol=2e-5, atol=2e-5)

@pytest.mark.parametrize("inn,expected_r", CASES)
@pytest.mark.parametrize("nthreads", WIDTHS)
def test_cuda_sim_invariant_to_block_width(inn, expected_r, nthreads):
    p, r = _factor_pow2(inn)
    seed = 3
    torch.manual_seed(1)
    x = torch.randn(inn, dtype=torch.float32)
    signs = _kron_signs(inn, seed, "cpu").to(torch.float32)
    M = _small_ortho(r, "cpu", torch.float32).tolist()
    inv_sqrt_p = 1.0 / math.sqrt(p)

    got = _cuda_kernel_sim(x.tolist(), signs.tolist(), inn, p, r, inv_sqrt_p,
                           True, nthreads=nthreads, M=M)
    want = apply_hadamard_kron(x, inn, seed, transpose=True)
    torch.testing.assert_close(torch.tensor(got, dtype=torch.float32), want, rtol=2e-5, atol=2e-5)

@pytest.mark.parametrize("inn,expected_r", CASES)
@pytest.mark.parametrize("nthreads", WIDTHS)
def test_no_race_and_full_cover(inn, expected_r, nthreads):
    p, r = _factor_pow2(inn)
    seed = 11
    signs = _kron_signs(inn, seed, "cpu").to(torch.float32)
    M = _small_ortho(r, "cpu", torch.float32).tolist()
    trace: list = []
    _cuda_kernel_sim([0.0] * inn, signs.tolist(), inn, p, r, 1.0 / math.sqrt(p),
                     True, nthreads=nthreads, M=M, trace=trace)

    assert len(trace) == max(1, p.bit_length() - 1), f"expected log2(p) steps, got {len(trace)}"
    for length, written in trace:
        slots = [s for _, ia, ib in written for s in (ia, ib)]
        assert len(slots) == len(set(slots)), f"RACE at len={length}: a slot written twice"
        assert set(slots) == set(range(inn)), f"INCOMPLETE cover at len={length}"

def test_generated_constants_match_torch_basis():
    for n in (3, 7):
        generated = torch.tensor(CUDA_PATCHER._real_ortho_rows(n), dtype=torch.float32)
        reference = _small_ortho(n, "cpu", torch.float32)
        torch.testing.assert_close(generated, reference, rtol=1e-6, atol=1e-6)

def test_cuda_patcher_does_not_reimplement_the_constant_generator():
    with open(os.path.join(_LLAMA_CPP, "add_hadamard_kron_cuda.py")) as f:
        src = f.read()
    assert "from add_hadamard_kron import _real_ortho_rows" in src, "must import the shared generator"
    assert "def _real_ortho_rows" not in src, "must NOT re-implement the generator"

def test_emitted_cuda_source_is_wellformed():
    src = CUDA_PATCHER._render_cu()
    assert src.count("{") == src.count("}"), "unbalanced braces in emitted CUDA source"
    for r in (1, 3, 7):
        assert f"hadamard_kron_f32_cuda<{r}>" in src, f"missing template instantiation for r={r}"
    assert "GGML_CUDA_HK_MAX_SHARED_FLOATS" in src
    assert "__HK_M3__" not in src and "__HK_M7__" not in src, "unsubstituted placeholder in emitted source"
    assert "HK_M3[3][3]" in src and "HK_M7[7][7]" in src, "constants missing from emitted source"
    
    assert "inn % (p * 2)" in src, "modulo operator was mangled by rendering"
    assert "r=%lld" in src, "GGML_ABORT format specifier was mangled by rendering"

    cuh = CUDA_PATCHER.CUH_SOURCE.replace("__HK_MAX_SHARED__", str(CUDA_PATCHER.HK_MAX_SHARED_FLOATS))
    assert f"GGML_CUDA_HK_MAX_SHARED_FLOATS {CUDA_PATCHER.HK_MAX_SHARED_FLOATS}" in cuh
    assert CUDA_PATCHER.HK_MAX_SHARED_FLOATS * 4 == 49152, "shared bound must stay at the portable 48 KB"

def test_supports_op_guard_covers_the_cpu_preconditions():
    guard = CUDA_PATCHER.SUPPORTS_CASE
    for needed in ("GGML_TYPE_F32", "ggml_is_contiguous", "GGML_CUDA_HK_MAX_SHARED_FLOATS",
                   "hk_r == 1 || hk_r == 3 || hk_r == 7"):
        assert needed in guard, f"supports_op guard is missing {needed!r}"
    assert "GGML_ABORT" not in guard, "supports_op must narrow, never abort"

def test_patcher_refuses_tree_without_cpu_op(tmp_path):
    root = tmp_path / "llamacpp"
    (root / "ggml" / "include").mkdir(parents=True)
    (root / "ggml" / "include" / "ggml.h").write_text("// no sasori op here\n")
    with pytest.raises(SystemExit) as exc:
        CUDA_PATCHER.main(str(root))
    assert "add_hadamard_kron.py FIRST" in str(exc.value)

def _fake_tree(tmp_path, include_prefix="ggml-cuda/"):
    root = tmp_path / "llamacpp"
    (root / "ggml" / "include").mkdir(parents=True)
    (root / "ggml" / "include" / "ggml.h").write_text("GGML_OP_HADAMARD_KRON,\nGGML_OP_COUNT,\n")
    cuda = root / "ggml" / "src" / "ggml-cuda"
    cuda.mkdir(parents=True)
    (cuda / "CMakeLists.txt").write_text('file(GLOB   GGML_SOURCES_CUDA "*.cu")\n')
    (cuda / "ggml-cuda.cu").write_text(
        f'#include "{include_prefix}common.cuh"\n'
        f'#include "{include_prefix}mmvq.cuh"\n'
        "\n"
        "static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {\n"
        "    switch (dst->op) {\n"
        "        case GGML_OP_ADD:\n"
        "            ggml_cuda_op_add(ctx, dst);\n"
        "            break;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {\n"
        "    switch (op->op) {\n"
        "        case GGML_OP_ADD:\n"
        "            return true;\n"
        "        default:\n"
        "            return false;\n"
        "    }\n"
        "}\n"
    )
    return root

def test_patcher_applies_all_edits(tmp_path):
    root = _fake_tree(tmp_path)
    assert CUDA_PATCHER.main(str(root)) == 0

    cuda = root / "ggml" / "src" / "ggml-cuda"
    assert (cuda / "hadamard-kron.cuh").is_file()
    cu = (cuda / "hadamard-kron.cu").read_text()
    assert "hadamard_kron_f32_cuda" in cu and "HK_M7[7][7]" in cu

    main_cu = (cuda / "ggml-cuda.cu").read_text()
    assert '#include "ggml-cuda/hadamard-kron.cuh"' in main_cu
    assert "ggml_cuda_op_hadamard_kron(ctx, dst)" in main_cu
    
    assert main_cu.index("ggml_cuda_op_hadamard_kron(ctx, dst)") < main_cu.index("hk_r == 1")
    assert "GGML_CUDA_HK_MAX_SHARED_FLOATS" in main_cu

@pytest.mark.parametrize("prefix", ["ggml-cuda/", ""])
def test_include_anchor_handles_both_layouts(tmp_path, prefix):
    root = _fake_tree(tmp_path, include_prefix=prefix)
    assert CUDA_PATCHER.main(str(root)) == 0
    main_cu = (root / "ggml" / "src" / "ggml-cuda" / "ggml-cuda.cu").read_text()
    assert f'#include "{prefix}hadamard-kron.cuh"' in main_cu

def test_patcher_is_idempotent(tmp_path):
    root = _fake_tree(tmp_path)
    CUDA_PATCHER.main(str(root))
    first = (root / "ggml" / "src" / "ggml-cuda" / "ggml-cuda.cu").read_text()
    CUDA_PATCHER.main(str(root))
    second = (root / "ggml" / "src" / "ggml-cuda" / "ggml-cuda.cu").read_text()
    assert first == second, "second run modified the tree again (not idempotent)"

def test_patcher_refuses_when_cmake_stops_globbing(tmp_path):
    root = tmp_path / "llamacpp"
    (root / "ggml" / "include").mkdir(parents=True)
    (root / "ggml" / "include" / "ggml.h").write_text("GGML_OP_HADAMARD_KRON,\n")
    (root / "ggml" / "src" / "ggml-cuda").mkdir(parents=True)
    (root / "ggml" / "src" / "ggml-cuda" / "CMakeLists.txt").write_text(
        'set(GGML_SOURCES_CUDA mmq.cu mmvq.cu)\n')
    with pytest.raises(SystemExit) as exc:
        CUDA_PATCHER.main(str(root))
    assert "glob" in str(exc.value).lower()
