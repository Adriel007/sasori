import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_WT = os.path.dirname(os.path.dirname(_HERE))                     
os.environ.setdefault("POC_ROOT", _WT)
sys.path[:0] = [os.path.join(_WT, "sasori", "src"), os.path.join(_WT, "sasori", "scripts")]

import importlib.util                                             

from sasori.rotate import hadamard_kron                           
import rd2_gptq_ef as rd2                                         

_CD_PATH = os.path.join(_WT, "sasori", "scripts", "convert_direct.py")

def _load_cd():
    spec = importlib.util.spec_from_file_location("cd_mod_test", _CD_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def _spd(B, inn, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(B, inn, inn, generator=g, dtype=torch.float32)
    return torch.matmul(A, A.transpose(-1, -2)) + inn * torch.eye(inn)

def test_h_rot_e_rt_h_r():
    inn, n = 768, 96
    R, (p, r) = hadamard_kron(inn, seed=0, dev="cpu", dtype=torch.float64)
    assert (p, r) == (256, 3)
    a = torch.randn(n, inn, dtype=torch.float64)
    H_crua = a.t() @ a
    H_rot = (a @ R).t() @ (a @ R)
    assert torch.allclose(H_rot, R.t() @ H_crua @ R, atol=1e-6, rtol=1e-5)
    assert (H_rot - H_crua).abs().max() > 1e-2

def test_deploy_true_nao_de_rotaciona_e_roundtrip_pow2():
    B, out, inn, K, g = 4, 16, 32, 2, 32                          
    Wg = torch.Generator().manual_seed(1)
    W = torch.randn(B, out, inn, generator=Wg, dtype=torch.float32)
    H = _spd(B, inn, seed=2)
    d_false = rd2.gptq_ternary_kplane_batched_foldlocal(W, H, K, g, seed=0, ef=True, deploy=False)
    d_true = rd2.gptq_ternary_kplane_batched_foldlocal(W, H, K, g, seed=0, ef=True, deploy=True)
    R, _ = hadamard_kron(inn, seed=0, dev="cpu", dtype=torch.float32)
    assert not torch.allclose(d_true, d_false, atol=1e-4)                       
    assert torch.allclose(torch.matmul(d_true, R.t()), d_false, atol=1e-5)      

def test_deploy_true_usa_kronecker_nao_haar_em_768():
    os.environ["RD10_DEPLOY_ROT"] = "0"                           
    B, out, inn, K, g = 3, 24, 768, 2, 256
    Wg = torch.Generator().manual_seed(7)
    W = torch.randn(B, out, inn, generator=Wg, dtype=torch.float32)
    d_true = rd2.gptq_ternary_kplane_batched_foldlocal(W, None, K, g, seed=0, ef=False, deploy=True)
    R, _ = hadamard_kron(inn, seed=0, dev="cpu", dtype=torch.float32)
    Wh_manual = rd2._batched_datafree_quant(torch.matmul(W.float(), R), K, g)
    assert torch.allclose(d_true, Wh_manual.to(W.dtype), atol=1e-6)             
    d_false = rd2.gptq_ternary_kplane_batched_foldlocal(W, None, K, g, seed=0, ef=False, deploy=False)
    assert not torch.allclose(d_true, d_false, atol=1e-3)                       

def test_deploy_false_regressao_bit_identica():
    os.environ["RD10_DEPLOY_ROT"] = "0"
    for inn in (32, 768):                                         
        B, out, K, g = 3, 16, 2, min(256, inn)
        Wg = torch.Generator().manual_seed(11 + inn)
        W = torch.randn(B, out, inn, generator=Wg, dtype=torch.float32)
        H = _spd(B, inn, seed=13 + inn)
        got = rd2.gptq_ternary_kplane_batched_foldlocal(W, H, K, g, seed=0, ef=True, deploy=False)
        R = rd2._fold_rotation(inn, 0, W.device, torch.float32)   
        W_rot = torch.matmul(W.float(), R)
        H_rot = torch.matmul(torch.matmul(R.t(), H.to(torch.float32)), R)
        Wh_rot, _, _ = rd2.gptq_ternary_kplane_batched(W_rot, H_rot, K, g, percdamp=0.01)
        ref = torch.matmul(Wh_rot, R.t()).to(W.dtype)
        assert torch.equal(got, ref), f"deploy=False mudou p/ inn={inn} (regressao)"

def test_moe_quantize_experts_reproduz_foldlocal_deploy():
    cd = _load_cd()
    B, out, inn, K, g = 4, 16, 768, 2, 256                       
    W = torch.randn(B, out, inn, generator=torch.Generator().manual_seed(3), dtype=torch.float32)
    H = _spd(B, inn, seed=4)
    R, _ = hadamard_kron(inn, seed=0, dev="cpu", dtype=torch.float32)
    kp = cd._moe_quantize_experts(W, R, H, torch.ones(B, dtype=torch.bool), K, g, ef=True)
    deq = kp.dequantize().reshape(B, out, inn)
    ref = rd2.gptq_ternary_kplane_batched_foldlocal(W, H, K, g, seed=0, ef=True, deploy=True)
    assert torch.allclose(deq, ref, atol=1e-5)
    assert kp.ef_used is True and list(kp.shape) == [B * out, inn]

def test_moe_quantize_experts_faminto_e_datafree_rotacionado():
    from sasori.reconstruct import quantize_matrix_k
    cd = _load_cd()
    B, out, inn, K, g = 3, 16, 768, 2, 256
    W = torch.randn(B, out, inn, generator=torch.Generator().manual_seed(5), dtype=torch.float32)
    H = _spd(B, inn, seed=6)
    R, _ = hadamard_kron(inn, seed=0, dev="cpu", dtype=torch.float32)
    kp = cd._moe_quantize_experts(W, R, H, torch.tensor([True, False, True]), K, g, ef=True)
    deq = kp.dequantize().reshape(B, out, inn)
    df_e1 = quantize_matrix_k(W[1].float() @ R, K, group=g).dequantize()
    assert torch.allclose(deq[1], df_e1, atol=1e-5)              

def test_writer_moe_nao_pre_rotaciona_o_dir():
    src = open(_CD_PATH, encoding="utf-8").read()
    assert "_rotate_hf_to_tempdir_moe" not in src               
    assert "wired but NOT implemented" not in src               
    assert "moe_kp_by_name" in src and "_moe_layer_proj(name)" in src
    assert "sem KPlane pre-quantizado" in src                   
    assert "_experts_are_fused" in src                          
    assert "sasori.moe_rot." in src and '"signs_in"' in src and '"signs_mid"' in src
