from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_SKIP_EXACT = {"output.weight", "token_embd.weight"}

def _is_target(name: str, n_dims: int) -> bool:
    if name in _SKIP_EXACT or name.endswith(".bias") or name.endswith("_norm.weight"):
        return False
    if "ffn_gate_inp" in name:            
        return False
    return n_dims in (2, 3)

def _adapter_path(dst: str) -> str:
    return (dst[:-5] if dst.endswith(".gguf") else dst) + ".lora.gguf"

def inject_tqkp(src: str, dst: str, K: int = 3, group: int = 256, niter: int = 25,
                device: str | None = None, scale_fmt: str = "f16", asym: bool = False,
                lowrank: bool = False, lr_rank: int = 128, workers: int = 1,
                row_chunk: int = 0) -> str:
    import gguf
    import torch

    from .ggml_types import BY_KG, BY_KGF
    from .gguf_writer import (lr_bpw, register_tqkp, register_tqkp_asym, register_tqkp_q4k6,
                              write_lora_adapter_gguf)
    from .pack import QK_SUPER, bytes_per_block_k, bytes_per_block_q4k6, pack_kplane, pack_q4k6
    from .reconstruct import lowrank_residual_svd, quantize_matrix_k

    if scale_fmt not in ("f16", "q4k6"):
        raise ValueError(f"scale_fmt must be 'f16' or 'q4k6', got {scale_fmt!r}")
    g = group
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if asym:
        if K != 1 or g != 256 or scale_fmt != "f16":
            raise ValueError("asymmetric single-plane (TQ1PA) requires K=1, group=256, scale_fmt='f16'; "
                             f"got K={K}, group={g}, scale_fmt={scale_fmt!r}")
    elif scale_fmt == "q4k6":
        if (K, g, "q4k6") not in BY_KGF:                  
            raise ValueError(f"no TQ{ K} P_Q4K6 ggml type for (K={K}, group={g}); q4k6 is g=32 only")
    elif (K, g) not in BY_KG:                              
        raise ValueError(f"no TQ{ K} P ggml type for (K={K}, group={g}); known: {sorted(BY_KG)}")

    r = gguf.GGUFReader(src)
    if asym:
        tqkp = register_tqkp_asym(K, g)
    elif scale_fmt == "q4k6":
        tqkp = register_tqkp_q4k6(K, g)
    else:
        tqkp = register_tqkp(K, g)
    _pack = pack_q4k6 if scale_fmt == "q4k6" else pack_kplane
    type_id = int(tqkp)
    arch = str(bytes(r.fields["general.architecture"].parts[-1]), "utf-8")        if "general.architecture" in r.fields else "llama"
    w = gguf.GGUFWriter(dst, arch)
    ftype = {1: 190, 2: 191, 3: 192, 4: 193}.get(K)

    for key, field in r.fields.items():                       
        if key.startswith("GGUF."):
            continue
        vtype = field.types[0]
        sub = field.types[1] if vtype == gguf.GGUFValueType.ARRAY and len(field.types) > 1 else None
        if key == "general.file_type" and ftype is not None:
            w.add_uint32(key, ftype)
        else:
            w.add_key_value(key, field.contents(), vtype, sub_type=sub)

    n_q = n_copy = 0
    targets = [t for t in r.tensors if _is_target(t.name, len(list(t.shape)))]
    if asym:
        bpb = bytes_per_block_k(QK_SUPER, K, g, asym=True)
    elif scale_fmt == "q4k6":
        bpb = bytes_per_block_q4k6(QK_SUPER, K, g)
    else:
        bpb = bytes_per_block_k(QK_SUPER, K, g)
    type_tag = "TQ1PA" if asym else (f"TQ{K}P_Q4K6" if scale_fmt == "q4k6" else f"TQ{K}P")
    adapters: dict[str, tuple] = {}                           
    t_quant = 0.0
    t0 = time.time()

    candidates = [t for t in r.tensors if _is_target(t.name, len(list(t.shape)))
                  and int(np.asarray(t.data).shape[-1]) % QK_SUPER == 0]

    def _quantize_tensor(t):
        data = np.asarray(t.data)
        W = torch.from_numpy(data.astype(np.float32)).to(dev)
        if W.dim() == 3:
            E, out, inn = W.shape
            kp = quantize_matrix_k(W.reshape(E * out, inn), K, group=g, niter=niter, asym=asym,
                                   row_chunk=row_chunk)
        else:
            kp = quantize_matrix_k(W, K, group=g, niter=niter, asym=asym, row_chunk=row_chunk)
        return t.name, data, W, kp

    effective_workers = 1 if str(dev).startswith("cuda") else max(1, workers)
    if workers > 1 and effective_workers == 1:
        print("[inject] GPU device: forcing workers=1 to avoid concurrent CUDA allocations", file=sys.stderr)
    pool = ThreadPoolExecutor(max_workers=effective_workers)
    candidate_index = 0
    quantized: dict[str, tuple] = {}

    def _fill_quantized_batch() -> None:
        nonlocal candidate_index, quantized
        batch = candidates[candidate_index:candidate_index + effective_workers]
        candidate_index += len(batch)
        quantized = {name: (data, W, kp) for name, data, W, kp in pool.map(_quantize_tensor, batch)}

    try:
        for t in r.tensors:
            in_dim = int(np.asarray(t.data).shape[-1])
            if _is_target(t.name, len(list(t.shape))) and in_dim % QK_SUPER == 0:
                if not quantized:
                    _fill_quantized_batch()
                data, W, kp = quantized.pop(t.name)
                ts = time.time()
                inn = int(data.shape[-1])
                if lowrank and W.dim() == 2:              
                    U, Vrow = lowrank_residual_svd(W, kp, lr_rank)
                    adapters[t.name] = (U.cpu(), Vrow.cpu())
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                t_quant += time.time() - ts
                nb = inn // QK_SUPER
                byte_shape = list(data.shape[:-1]) + [nb * bpb]
                raw = np.frombuffer(_pack(kp), dtype=np.uint8).reshape(byte_shape)
                w.add_tensor(t.name, raw, raw_dtype=tqkp)
                n_q += 1
                print(f"[{n_q}/{len(targets)}] {t.name} {tuple(data.shape)} -> {type_tag} "
                      f"(quant {t_quant:.1f}s wall {time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
            elif _is_target(t.name, len(list(t.shape))):
                raise ValueError(
                    f"quantizable tensor {t.name!r} has input dimension {in_dim}, which is not a "
                    f"multiple of the TQ super-block {QK_SUPER}; refusing to copy it as FP silently")
            else:
                w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
                n_copy += 1
    finally:
        pool.shutdown(wait=True)

    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    tag = type_tag
    print(f"{tag} GGUF (g={g}): {dst} | quantized {n_q}, copied {n_copy} | type id {type_id} "
          f"| bpw {bpb*8/QK_SUPER:.4f} | quant {t_quant:.1f}s wall {time.time()-t0:.1f}s", file=sys.stderr)
    if lowrank:
        if not adapters:
            raise RuntimeError("--lowrank requested but no 2-D target linear was found to adapt")
        ap = _adapter_path(dst)
        write_lora_adapter_gguf(adapters, ap, arch=arch)
        print(f"LoRA adapter (r={lr_rank}, fp16): {ap} | {len(adapters)} linears | "
              f"lr_bpw {lr_bpw(adapters):.4f} (added over the adapted linears)", file=sys.stderr)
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
                      niter: int = 25, device: str | None = None,
                      ef: bool = False, ncalib: int = 512, calib_seed: int = 0,
                      scale_fmt: str = "f16", asym: bool = False,
                      rot: bool = False, rot_seed: int = 0, r2: bool = True,
                      rot_dtype: str = "float32", rot_gate: bool = True,
                      rot_gate_tol: float = 1e-2,
                      moe: bool = False, moe_seed: int = 0,
                      lowrank: bool = False, lr_rank: int = 128, lm_only: bool = False,
                      workers: int = 1, hprop: bool = False, rotb: bool = False,
                      kmap: str | None = None, quant_vision: bool = False,
                      ef_map_min: float = 0.90) -> str:
    from pathlib import Path
    from sysconfig import get_path
    source_driver = Path(__file__).resolve().parents[2] / "scripts" / "convert_direct.py"
    installed_driver = Path(get_path("data")) / "sasori" / "convert_direct.py"
    driver = source_driver if source_driver.exists() else installed_driver
    if not driver.exists():
        raise FileNotFoundError(
            "convert_direct.py was not installed; reinstall sasori from a wheel/source distribution "
            "that includes its direct-conversion driver")
    cmd = [sys.executable, str(driver), hf_dir, "-o", dst, "--K", str(K), "--group", str(group),
           "--niter", str(niter), "--llama-cpp", llama_cpp]
    if device:
        cmd += ["--device", device]
    if ef:
        cmd += ["--ef", "--ncalib", str(ncalib), "--calib-seed", str(calib_seed)]
    if scale_fmt != "f16":
        cmd += ["--scale", scale_fmt]
    if asym:
        cmd += ["--asym"]
    if lm_only:
        cmd += ["--lm-only"]
    if rot:
        cmd += ["--rot", "--rot-seed", str(rot_seed), "--rot-dtype", rot_dtype,
                "--rot-gate-tol", str(rot_gate_tol)]
        if not r2:
            cmd += ["--no-r2"]
        if not rot_gate:
            cmd += ["--no-rot-gate"]
    if moe:
        cmd += ["--moe", "--moe-seed", str(moe_seed)]
    if lowrank:
        cmd += ["--lowrank", "--lr-rank", str(lr_rank)]
    if workers != 1:
        cmd += ["--workers", str(workers)]
    if hprop:
        cmd += ["--hprop"]
    if rotb:
        cmd += ["--rotb"]
    if kmap:
        cmd += ["--kmap", kmap]
    if quant_vision:
        cmd += ["--quant-vision"]
    if ef_map_min != 0.90:
        cmd += ["--ef-map-min", str(ef_map_min)]
    print("running:", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    return dst
