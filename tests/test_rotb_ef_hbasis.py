import os
import re
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.rotate import _build_down_H, _install_down_online_hook_  

def test_h_rotacionada_e_rt_h_r():
    inn, n = 7 * 8, 64                                    
    dev = "cpu"
    R, _, _, (p, r) = _build_down_H(inn, seed=0, dev=dev, mr_mode="fixed", signs=True)
    assert (p, r) == (8, 7)
    a = torch.randn(n, inn, dtype=torch.float32)
    H_crua = a.T @ a
    H_rot = (a @ R).T @ (a @ R)
    assert torch.allclose(H_rot, R.T @ H_crua @ R, atol=1e-3, rtol=1e-4)
    
    assert (H_rot - H_crua).abs().max() > 1e-2

def test_hook_online_preserva_funcao_do_down_fundido():
    inn, out = 7 * 8, 16
    R, _, _, _ = _build_down_H(inn, seed=0, dev="cpu", mr_mode="fixed", signs=True)
    ref = nn.Linear(inn, out, bias=False)
    fused = nn.Linear(inn, out, bias=False)
    with torch.no_grad():
        fused.weight.copy_(ref.weight @ R)                
    a = torch.randn(4, inn)
    assert not torch.allclose(fused(a), ref(a), atol=1e-3)         
    _install_down_online_hook_({"layers": [{"down": fused}]}, R)
    assert torch.allclose(fused(a), ref(a), atol=1e-3)             

def test_writer_reinstala_hook_antes_de_collect_H():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "scripts", "convert_direct.py")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    i_hook = src.find("_install_down_online_hook_")
    i_coll = src.find("Hs = _collect_H(")
    assert i_hook != -1, "writer perdeu a reinstalação do hook Rᵀx (bug §0d volta: H na base crua)"
    assert i_hook < i_coll, "hook Rᵀx tem de ser instalado ANTES da coleta de H"
    assert re.search(r"for _h in _rotb_hooks:.*\n\s*_h\.remove\(\)", src), "hook não é removido após a coleta"
    assert re.search(r"finally:\s*\n\s*for _h in _rotb_hooks:", src),        "a remoção do hook tem de estar em `finally` — se _collect_H levantar (OOM), o hook vazaria"
    assert "--rotb --ef sem companion" in src, "falta o refuse LOUD quando não há companion de rotação"
    assert "torch.equal(_sv, _sv_ref)" in src,        "faltou comparar os sinais RE-DERIVADOS com o companion: re-derivar R e confiar que bate com o "        "que foi fundido em W_down@R é a MESMA classe de erro que este patch conserta"
