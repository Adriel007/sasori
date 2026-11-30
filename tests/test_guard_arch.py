import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.guards import guard_architecture  

class _Args:
    rot = False
    rotb = False
    lm_only = False

def _hf_dir(tmp_path, cfg, name="m"):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d

def test_recusa_multimodal_sem_lm_only(tmp_path):
    d = _hf_dir(tmp_path, {"architectures": ["Qwen2_5_VLForConditionalGeneration"],
                           "vision_config": {"hidden_size": 1280}})
    with pytest.raises(SystemExit) as ei:
        guard_architecture(d, _Args())
    assert "mmproj" in str(ei.value)                      

def test_lm_only_permite_multimodal(tmp_path):
    d = _hf_dir(tmp_path, {"architectures": ["Gemma3ForConditionalGeneration"], "vision_config": {}})
    a = _Args()
    a.lm_only = True
    guard_architecture(d, a)                              

@pytest.mark.parametrize("arch", ["T5ForConditionalGeneration", "ChatGLMForConditionalGeneration",
                                  "ChameleonForConditionalGeneration", "Sarashina2VisionForCausalLM",
                                  "Exaone4_5_ForConditionalGeneration"])
def test_texto_puro_nao_e_falso_positivo(tmp_path, arch):
    guard_architecture(_hf_dir(tmp_path, {"architectures": [arch]}, arch), _Args())

@pytest.mark.parametrize("cfg", [
    {"architectures": ["MllamaForConditionalGeneration"], "vision_config": {}},
    {"architectures": ["Qwen3OmniMoeForConditionalGeneration"], "audio_config": {}},
    {"architectures": ["UltravoxModel"], "whisper_config": {}},
    {"architectures": ["SomeVLForCausalLM"]},                    
])
def test_vlm_nao_escapa(tmp_path, cfg):
    with pytest.raises(SystemExit):
        guard_architecture(_hf_dir(tmp_path, cfg, cfg["architectures"][0]), _Args())

def test_recusa_rot_em_moe(tmp_path):
    a = _Args()
    a.rot = True
    with pytest.raises(SystemExit) as ei:
        guard_architecture(_hf_dir(tmp_path, {"architectures": ["Qwen3MoeForCausalLM"],
                                              "num_experts": 128}), a)
    assert "router" in str(ei.value)

@pytest.mark.parametrize("cfg,onde", [
    ({"architectures": ["DbrxForCausalLM"], "ffn_config": {"moe_num_experts": 16}}, "dbrx-aninhado"),
    ({"architectures": ["X"], "llm_config": {"n_routed_experts": 64}}, "alias-llm_config"),
    ({"architectures": ["X"], "text_config": {"hidden_size": 4096}, "num_local_experts": 8}, "topo-sob-text_config"),
])
def test_moe_aninhado_nao_escapa(tmp_path, cfg, onde):
    a = _Args()
    a.rot = True
    with pytest.raises(SystemExit):
        guard_architecture(_hf_dir(tmp_path, cfg, onde), a)

def test_moe_data_free_e_denso_rotado_passam(tmp_path):
    guard_architecture(_hf_dir(tmp_path, {"architectures": ["Qwen3MoeForCausalLM"], "num_experts": 128},
                               "moe"), _Args())           
    a = _Args()
    a.rot = True
    guard_architecture(_hf_dir(tmp_path, {"architectures": ["Qwen3ForCausalLM"]}, "denso"), a)

def test_campo_de_experts_nao_numerico_nao_quebra(tmp_path):
    guard_architecture(_hf_dir(tmp_path, {"architectures": ["X"], "num_experts": "muitos"}), _Args())

def test_sem_config_json_nao_bloqueia(tmp_path):
    guard_architecture(tmp_path, _Args())

def test_lm_only_chega_ao_writer_pelo_cli(monkeypatch, tmp_path):
    import sasori.cli as clim
    from sasori import convert as convmod

    grabbed = {}
    monkeypatch.setattr(clim, "_cmd_quantize", lambda a: grabbed.__setitem__("ns", a) or 0)
    clim.main(["quantize", str(tmp_path), "-o", "o.gguf", "--K", "3", "--lm-only"])
    assert grabbed["ns"].lm_only is True                       

    cmds = []
    monkeypatch.setattr(convmod.subprocess, "run", lambda cmd, **kw: cmds.append(cmd))
    monkeypatch.setattr(convmod.os.path, "getsize", lambda p: 1)
    convmod.hf_to_tqkp_direct(str(tmp_path), "o.gguf", "/llama", K=3, lm_only=True)
    assert "--lm-only" in cmds[0]                               

def test_via_f16_tambem_e_guardado(monkeypatch, tmp_path):
    import sasori.cli as clim
    d = _hf_dir(tmp_path, {"architectures": ["Qwen2_5_VLForConditionalGeneration"], "vision_config": {}}, "vlm")
    with pytest.raises(SystemExit) as ei:
        clim.main(["quantize", str(d), "-o", "o.gguf", "--K", "3", "--via-f16", "--llama-cpp", "/llama"])
    assert "mmproj" in str(ei.value)

def test_gate_de_mapeamento_da_H_existe_no_writer():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "scripts", "convert_direct.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "EF_MAP_MIN_DEFAULT" in src, "faltou o piso da fração de H mapeadas"
    assert "if frac < a.ef_map_min:" in src, "o gate não compara a fração contra o piso"
    i_gate = src.find("if frac < a.ef_map_min:")
    assert "raise SystemExit" in src[i_gate:i_gate + 400], "o gate tem de ABORTAR, não só avisar"
    assert "--ef-map-min" in src, "faltou a escapatória consciente (flag)"

def test_piso_do_gate_e_alto_o_bastante():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "scripts", "convert_direct.py"), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("EF_MAP_MIN_DEFAULT"):
                assert float(line.split("=")[1].split("#")[0].strip()) >= 0.85
                return
    raise AssertionError("EF_MAP_MIN_DEFAULT não encontrado")
