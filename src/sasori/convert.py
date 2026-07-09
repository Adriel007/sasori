from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

_SKIP_EXACT = {"output.weight", "token_embd.weight"}

def _is_target(name: str, n_dims: int) -> bool:
    if name in _SKIP_EXACT or name.endswith(".bias") or name.endswith("_norm.weight"):
        return False
    if "ffn_gate_inp" in name:            
        return False
    return n_dims in (2, 3)

def inject_tqkp(src: str, dst: str, K: int = 3, group: int = 256, niter: int = 25,
                device: str | None = None) -> str:
    import gguf
    import torch

    from .ggml_types import BY_KG
    from .gguf_writer import register_tqkp
    from .pack import QK_SUPER, bytes_per_block_k, pack_kplane
    from .reconstruct import quantize_matrix_k

    g = group
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if (K, g) not in BY_KG:                                
        raise ValueError(f"no TQ{ K} P ggml type for (K={K}, group={g}); known: {sorted(BY_KG)}")

    r = gguf.GGUFReader(src)
    tqkp = register_tqkp(K, g)
    type_id = int(tqkp)
    arch = str(bytes(r.fields["general.architecture"].parts[-1]), "utf-8")        if "general.architecture" in r.fields else "llama"
    w = gguf.GGUFWriter(dst, arch)

    for key, field in r.fields.items():                       
        if key.startswith("GGUF."):
            continue
        vtype = field.types[0]
        sub = field.types[1] if vtype == gguf.GGUFValueType.ARRAY and len(field.types) > 1 else None
        w.add_key_value(key, field.contents(), vtype, sub_type=sub)

    n_q = n_copy = 0
    targets = [t for t in r.tensors if _is_target(t.name, len(list(t.shape)))]
    bpb = bytes_per_block_k(QK_SUPER, K, g)
    t_quant = 0.0
    t0 = time.time()
    for t in r.tensors:
        in_dim = int(np.asarray(t.data).shape[-1])
        if _is_target(t.name, len(list(t.shape))) and in_dim % QK_SUPER == 0:
            data = np.asarray(t.data)
            ts = time.time()
            W = torch.from_numpy(data.astype(np.float32)).to(dev)
            if W.dim() == 3:
                E, out, inn = W.shape
                kp = quantize_matrix_k(W.reshape(E * out, inn), K, group=g, niter=niter)
            else:
                out, inn = W.shape
                kp = quantize_matrix_k(W, K, group=g, niter=niter)
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t_quant += time.time() - ts
            nb = inn // QK_SUPER
            byte_shape = list(data.shape[:-1]) + [nb * bpb]
            raw = np.frombuffer(pack_kplane(kp), dtype=np.uint8).reshape(byte_shape)
            w.add_tensor(t.name, raw, raw_dtype=tqkp)
            n_q += 1
            print(f"[{n_q}/{len(targets)}] {t.name} {tuple(data.shape)} -> TQ{K}P "
                  f"(quant {t_quant:.1f}s wall {time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
        else:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
            n_copy += 1

    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"TQ{K}P GGUF (g={g}): {dst} | quantized {n_q}, copied {n_copy} | type id {type_id} "
          f"| bpw {bpb*8/QK_SUPER:.4f} | quant {t_quant:.1f}s wall {time.time()-t0:.1f}s", file=sys.stderr)
    return dst

def hf_to_f16_gguf(hf_dir: str, dst: str, llama_cpp: str) -> str:
    script = os.path.join(llama_cpp, "convert_hf_to_gguf.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found under --llama-cpp={llama_cpp}")
    cmd = [sys.executable, script, hf_dir, "--outfile", dst, "--outtype", "f16"]
    print("running:", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    return dst

def hf_to_tqkp_direct(hf_dir: str, dst: str, llama_cpp: str, K: int = 3, group: int = 256,
                      niter: int = 25, device: str | None = None) -> str:
    from pathlib import Path
    driver = Path(__file__).resolve().parents[2] / "scripts" / "convert_direct.py"
    if not driver.exists():
        raise FileNotFoundError(f"convert_direct.py not found at {driver}")
    cmd = [sys.executable, str(driver), hf_dir, "-o", dst, "--K", str(K), "--group", str(group),
           "--niter", str(niter), "--llama-cpp", llama_cpp]
    if device:
        cmd += ["--device", device]
    print("running:", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    return dst
