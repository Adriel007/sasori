from __future__ import annotations

import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS = os.path.join(_ROOT, "scripts")
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, _ROOT + "/src")

import make_kmap as mk  
import convert_direct as cd  

def test_bpw_constants_arithmetic():
    
    assert mk._BPW_G256[2] == (2 * 64 + 2 * 2) * 8 / 256 == 4.125
    assert mk._BPW_G256[3] == (3 * 64 + 3 * 2) * 8 / 256 == 6.1875

def test_bpw_constants_match_pack():
    
    pytest.importorskip("torch")
    from sasori.pack import bytes_per_block_k
    assert mk._BPW_G256[2] == bytes_per_block_k(256, 2, 256) * 8 / 256
    assert mk._BPW_G256[3] == bytes_per_block_k(256, 3, 256) * 8 / 256

def test_sqnr_policy_promotes_most_sensitive():
    
    sqnr = {0: 30.0, 1: 5.0, 2: 25.0, 3: 8.0}
    km = mk.sqnr_policy(sqnr, frac=0.5)
    assert km == {0: 2, 1: 3, 2: 2, 3: 3}
    assert mk.kmap_hist(km) == {2: 2, 3: 2}

def test_sqnr_policy_requires_full_cover():
    with pytest.raises(ValueError):
        mk.sqnr_policy({0: 1.0, 2: 2.0}, frac=0.5)   

def test_random_and_sqnr_are_bpw_matched():

    n = 28
    sqnr = {i: float(i) for i in range(n)}            
    km_sqnr = mk.sqnr_policy(sqnr, frac=0.5)
    km_rand = mk.random_policy(n, seed=0, frac=0.5)
    assert mk.kmap_hist(km_sqnr) == mk.kmap_hist(km_rand)
    assert mk.kmap_bpw(km_sqnr) == mk.kmap_bpw(km_rand)
    assert sum(v == 3 for v in km_sqnr.values()) == round(0.5 * n)

def test_random_policy_seed_deterministic_and_seed_sensitive():
    a = mk.random_policy(28, seed=0, frac=0.5)
    assert a == mk.random_policy(28, seed=0, frac=0.5)          
    assert a != mk.random_policy(28, seed=1, frac=0.5)          

def test_uniform_policies_bpw():
    assert mk.kmap_bpw(mk.uniform_policy(10, 2)) == 4.125
    assert mk.kmap_bpw(mk.uniform_policy(10, 3)) == 6.1875

def test_bpw_between_uniform_bounds():
    n = 20
    km = mk.random_policy(n, seed=3, frac=0.5)
    assert 4.125 < mk.kmap_bpw(km) < 6.1875                     

def test_load_kmap_partitions_name_and_layer_keys(tmp_path):
    spec = {"5": 3, "12": 2, "blk.7.attn_q.weight": 3}
    p = tmp_path / "km.json"
    p.write_text(json.dumps(spec))
    name_map, layer_map = cd._load_kmap(str(p))
    assert layer_map == {5: 3, 12: 2}
    assert name_map == {"blk.7.attn_q.weight": 3}

def test_load_kmap_inline_json():
    name_map, layer_map = cd._load_kmap('{"0": 2, "1": 3}')
    assert layer_map == {0: 2, 1: 3} and name_map == {}

@pytest.mark.parametrize("badK", [1, 4, 0])
def test_load_kmap_rejects_out_of_range_K(badK):
    with pytest.raises(SystemExit):
        cd._load_kmap(json.dumps({"0": badK}))

def test_resolve_kmap_precedence():
    name_map = {"blk.3.attn_q.weight": 3}
    layer_map = {3: 2, 5: 3}
    
    assert cd._resolve_kmap_K("blk.3.attn_q.weight", name_map, layer_map, 2) == 3
    
    assert cd._resolve_kmap_K("blk.3.ffn_down.weight", name_map, layer_map, 2) == 2
    assert cd._resolve_kmap_K("blk.5.ffn_up.weight", name_map, layer_map, 2) == 3
    
    assert cd._resolve_kmap_K("blk.9.attn_v.weight", name_map, layer_map, 2) == 2
    
    assert cd._resolve_kmap_K("token_embd.weight", name_map, layer_map, 3) == 3

def test_resolve_kmap_layer_regex_variants():
    layer_map = {4: 3}
    for nm in ("blk.4.attn_q.weight", "model.layers.4.self_attn.q_proj.weight",
               "transformer.h.4.attn.c_attn.weight", "blocks.4.mlp.fc1.weight"):
        assert cd._resolve_kmap_K(nm, {}, layer_map, 2) == 3
