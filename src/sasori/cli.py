from __future__ import annotations

import argparse
import os
import sys
import tempfile

def _k_arg(v: str):
    return v if v == "auto" else int(v)

def _cmd_quantize(a: argparse.Namespace) -> int:
    from .convert import hf_to_f16_gguf, hf_to_tqkp_direct, inject_tqkp
    from .guards import guard_architecture
    from .ggml_types import BY_KG, BY_KGF

    
    if a.K == "auto":
        if not os.path.isdir(a.input):
            sys.exit("error: --K auto requires an HF model directory (suggest-k needs a forward pass); "
                     "got a non-dir input")
        if not a.llama_cpp:
            sys.exit("error: --K auto (HF input) needs --llama-cpp <path>")
        from .predict_k import suggest_k
        r = suggest_k(a.input, task=a.task, target=a.target, device=a.device, n_prompts=a.n_prompts)
        a.K = int(r["suggested_K"])
        print(f"[--K auto] suggest-k (task={a.task}, target={a.target}): K={a.K}  "
              f"(bpw ~ {r.get('bpw', '?')})", file=sys.stderr)

    if a.scale == "q4k6":
        if (a.K, a.group, "q4k6") not in BY_KGF:
            gs = sorted({g for k, g, f in BY_KGF if f == "q4k6"})
            ks = sorted({k for k, g, f in BY_KGF if f == "q4k6"})
            sys.exit(f"error: no TQ{ K} P_Q4K6 ggml type for (K={a.K}, group={a.group}). "
                     f"q4k6 supports K={ks}, group={gs} only.")
    elif (a.K, a.group) not in BY_KG:
        ks = sorted({k for k, _ in BY_KG}); gs = sorted({g for _, g in BY_KG})
        sys.exit(f"error: no TQ{ K} P ggml type for (K={a.K}, group={a.group}). "
                 f"Supported K={ks}, group={gs}.")

    if a.asym:                                           
        if a.K != 1:
            sys.exit("error: --asym (asymmetric single-plane offset mu, TQ1PA) requires --K 1")
        if a.group != 256:
            sys.exit("error: --asym requires --group 256 (TQ1PA is g=256 only)")
        if a.scale != "f16":
            sys.exit("error: --asym is f16-only, incompatible with --scale q4k6")

    if a.lowrank and a.lr_rank < 1:
        sys.exit(f"error: --lr-rank must be >= 1, got {a.lr_rank}")

    if a.moe:                                            
        if a.rot:
            sys.exit("error: --moe (input-side fold-local expert rotation) is incompatible with --rot: "
                     "--rot is the OUTPUT-side rotA that collapses the MoE router (-46pp, R9/R7). Pick one.")
        if a.asym:
            sys.exit("error: --moe is incompatible with --asym (TQ1PA is a K=1 dense path, not the MoE fold-local)")
    if a.hprop and not a.ef:
        sys.exit("error: --hprop requires --ef (there is no Hessian to propagate otherwise)")

    src = a.input
    if os.path.isdir(src):                               
        if not a.llama_cpp:
            sys.exit("error: HF model input needs --llama-cpp <path-to-llama.cpp> (for the conversion package)")

        guard_architecture(src, a)
        if a.ef and a.via_f16:                           
            sys.exit("error: --ef (error-feedback) requires the direct HF path; it is not supported with --via-f16")
        if a.hprop and a.via_f16:
            sys.exit("error: --hprop requires the direct HF path; it is not supported with --via-f16")
        if a.rot and a.via_f16:                          
            sys.exit("error: --rot (rotation fusion) requires the direct HF path; it is not supported with --via-f16")
        if a.moe and a.via_f16:                          
            sys.exit("error: --moe (fold-local expert rotation) requires the direct HF path; it is not supported with --via-f16")
        if a.rotb and a.via_f16:
            sys.exit("error: --rotb requires the direct HF path; it is not supported with --via-f16")
        if a.kmap and a.via_f16:
            sys.exit("error: --kmap requires the direct HF path; it is not supported with --via-f16")
        if a.quant_vision and a.via_f16:
            sys.exit("error: --quant-vision requires the direct HF path; it is not supported with --via-f16")
        if a.via_f16:                                    
            tmp_f16 = a.f16_out or os.path.join(tempfile.gettempdir(), "sasori_f16.gguf")
            hf_to_f16_gguf(src, tmp_f16, a.llama_cpp)
            inject_tqkp(tmp_f16, a.output, K=a.K, group=a.group, niter=a.niter, device=a.device,
                        scale_fmt=a.scale, asym=a.asym, lowrank=a.lowrank, lr_rank=a.lr_rank,
                        workers=a.workers)
            if not a.f16_out and not a.keep_f16:
                os.remove(tmp_f16)
        else:                                            
            hf_to_tqkp_direct(src, a.output, a.llama_cpp, K=a.K, group=a.group, niter=a.niter,
                              device=a.device, ef=a.ef, ncalib=a.ncalib, calib_seed=a.calib_seed,
                              scale_fmt=a.scale, asym=a.asym,
                              rot=a.rot, rot_seed=a.rot_seed, r2=not a.no_r2, rot_dtype=a.rot_dtype,
                              rot_gate=not a.no_rot_gate, rot_gate_tol=a.rot_gate_tol,
                              moe=a.moe, moe_seed=a.moe_seed,
                              lowrank=a.lowrank, lr_rank=a.lr_rank, lm_only=a.lm_only,
                              workers=a.workers, hprop=a.hprop, rotb=a.rotb, kmap=a.kmap,
                              quant_vision=a.quant_vision, ef_map_min=a.ef_map_min)
    elif src.endswith(".gguf"):                          
        if a.ef:                                         
            sys.exit("error: --ef requires an HF model directory input (needs calibration forwards); got a .gguf")
        if a.rot:                                        
            sys.exit("error: --rot requires an HF model directory input (the rotation fuses into the torch weights); got a .gguf")
        if a.moe:                                        
            sys.exit("error: --moe requires an HF model directory input (the fold-local rotation fuses into the expert weights); got a .gguf")
        if a.hprop or a.rotb or a.kmap or a.quant_vision:
            sys.exit("error: --hprop/--rotb/--kmap/--quant-vision require an HF model directory and the direct path; got a .gguf")
        inject_tqkp(src, a.output, K=a.K, group=a.group, niter=a.niter, device=a.device,
                    scale_fmt=a.scale, asym=a.asym, lowrank=a.lowrank, lr_rank=a.lr_rank,
                    workers=a.workers)
    else:
        sys.exit(f"error: input must be a .gguf or an HF model dir, got {src!r}")

    print(f"wrote {a.output}")
    return 0

def _cmd_suggest_k(a: argparse.Namespace) -> int:
    from .predict_k import LOG2_3, suggest_k

    r = suggest_k(a.input, task=a.task, target=a.target, device=a.device,
                  n_prompts=a.n_prompts, calib_path=a.calib)

    print(f"\nsasori suggest-k  —  model: {a.input}")
    print(f"  task={r['task']}  target_retention={r['target']:.2f}  device={r['device']}")
    print(f"  probed {r['n_targets']} projection Linears; late layers "
          f"{r['late_layers']} of {r['n_layers']} (last ~25%); "
          f"{r['n_prompts']} prompts ({r['n_unique_prompts']} unique)")
    print("\n  measured late-activation SQNR (teacher-forced):")
    print(f"    SQNR(K=2) = {r['sqnr_k2']:+7.3f} dB")
    print(f"    SQNR(K=3) = {r['sqnr_k3']:+7.3f} dB")
    print(f"    gamma_hat = SQNR(3)-SQNR(2) = {r['gamma']:+.3f} dB/plane   "
          f"offset a = {r['offset_a']:+.3f} dB")
    print(f"\n  calibration (task={r['task']}): theta={r['theta_db']:.3f} dB  "
          f"sigma={r['sigma_db']:.3f} dB  r_inf={r['r_inf']:.3f}")
    print("  predicted retention R(K) = r_inf·Phi((a+gamma·K-theta)/sigma):")
    for K, Rk in sorted(r["predicted_R"].items()):
        mark = "  <- suggested" if K == r["suggested_K"] else ""
        print(f"    K={K}: R={Rk:6.3f}  (bpw~{K * LOG2_3:.2f}){mark}")
    print(f"\n  >> suggested K = {r['suggested_K']}   (bpw ~ {r['bpw']:.3f} trit-bits/param)")
    print(f"     deployed TQ{r['suggested_K']}P incl. f16 group-scales is higher "
          f"(TQ2P 4.125 / TQ3P 6.1875 bpw at group=256).")

    print("\n  CAVEATS (this is a heuristic, not a guarantee):")
    print("   - the shipped calibration is study-fit, not a universal guarantee (re-fit with")
    print("     scripts/calibrate_k_predictor.py on your own study data); calib_status:")
    print(f"       {r['calib_status']}")
    print("   - SQNR is teacher-forced (a proxy for, not a measurement of, downstream accuracy);")
    print("   - MoE expert tensors (3-D) are NOT probed here, only the attention/MLP Linears —")
    print("     a MoE model's true error may be larger than this SQNR suggests.")
    if r["task"] == "code":
        print("   - task=code is NOT calibrated (no code SQNR/retention pair); the K above is")
        print("     EXTRAPOLATED (+3 dB over math) — a rough upper guess, not a fit.")
    elif r["task"] == "math":
        print("   - task=math is TRIAGE-GRADE (fit RMSE ~0.18 / 18pp): good K ordering, imprecise")
        print("     value; for competition-hard math treat the suggestion as a FLOOR (+1 plane).")
    if r["warning"]:
        print(f"\n  WARNING: {r['warning']}")
    print("\n  This only suggests K; choose it in `sasori quantize ... --K <K>`.\n")
    return 0

def _free_vram_bytes() -> int | None:
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
    except (subprocess.SubprocessError, OSError):
        return None
    mibs = [int(x) for x in out.split() if x.strip().isdigit()]
    return min(mibs) * 1024 * 1024 if mibs else None

def _auto_ngl(gguf_path: str, ctx: int, reserve_gb: float,
              free_vram_gb: float | None = None) -> tuple[int, str]:
    import gguf
    from .gguf_writer import register_all_tqkp
    free = int(free_vram_gb * 2**30) if free_vram_gb is not None else _free_vram_bytes()
    if not free:
        return 0, "no NVIDIA GPU detected -> CPU only (-ngl 0)"
    register_all_tqkp()                                   
    r = gguf.GGUFReader(gguf_path)

    def _field_int(key: str, default: int = 0) -> int:
        return int(r.fields[key].parts[-1]) if key in r.fields else default

    arch = str(bytes(r.fields["general.architecture"].parts[-1]), "utf-8")        if "general.architecture" in r.fields else "llama"
    n_layers = _field_int(f"{arch}.block_count")
    if n_layers <= 0:
        return 0, "could not read block_count -> CPU only (-ngl 0)"
    layer_bytes = sum(int(t.n_bytes) for t in r.tensors if t.name.startswith("blk.0."))
    if layer_bytes <= 0:
        return 0, "could not size a transformer block -> CPU only (-ngl 0)"
    
    n_embd = _field_int(f"{arch}.embedding_length")
    n_head = _field_int(f"{arch}.attention.head_count")
    n_kv = _field_int(f"{arch}.attention.head_count_kv", n_head)
    head_dim = (n_embd // n_head) if n_head else 0
    kv_bytes = 2 * n_layers * ctx * n_kv * head_dim * 2 if head_dim else 0
    reserve = int(reserve_gb * 2**30) + kv_bytes
    budget = free - reserve
    if budget <= layer_bytes:
        return 0, (f"free VRAM {free/2**30:.1f}GB - reserve {reserve/2**30:.1f}GB "
                   f"< 1 layer ({layer_bytes/2**20:.0f}MB) -> CPU only (-ngl 0)")
    n = int(budget // layer_bytes)
    if n >= n_layers:
        return 999, (f"model fits: all {n_layers} layers on GPU "
                     f"(free {free/2**30:.1f}GB, reserve ~{reserve/2**30:.1f}GB) -> -ngl 999")
    return n, (f"hybrid: {n}/{n_layers} layers on GPU, {n_layers - n} on CPU "
               f"(free {free/2**30:.1f}GB, layer ~{layer_bytes/2**20:.0f}MB, "
               f"reserve ~{reserve/2**30:.1f}GB incl. KV@ctx{ctx})")

def _find_llama_bin(llama_cpp: str | None, name: str) -> str | None:
    import shutil
    if llama_cpp:
        for sub in ("build_cuda/bin", "build/bin", "bin", ""):
            cand = os.path.join(llama_cpp, sub, name)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    return shutil.which(name)

def _llama_has_cuda(binpath: str) -> bool:
    from pathlib import Path

    binary = Path(binpath).resolve()

    roots = (binary.parent.parent, binary.parent)
    for root in roots:
        cache = root / "CMakeCache.txt"
        try:
            text = cache.read_text(errors="ignore")
        except OSError:
            continue
        if "GGML_CUDA:BOOL=ON" in text or "GGML_CUDA=ON" in text:
            return True
    return False

def _cmd_run(a: argparse.Namespace) -> int:
    import subprocess

    if a.ctx <= 0:
        np_slots = 1
        for i, value in enumerate(a.rest):
            if value == "-np" and i + 1 < len(a.rest):
                try:
                    np_slots = max(1, int(a.rest[i + 1]))
                except ValueError:
                    pass
        a.ctx = max(8192, np_slots * 4096)
        mode = "serve" if a.serve else "run"
        print(f"[sasori {mode}] auto-ctx: {a.ctx} (-np {np_slots})", file=sys.stderr)
    binname = "llama-server" if a.serve else "llama-cli"
    binpath = _find_llama_bin(a.llama_cpp, binname)
    if binpath is None:
        sys.exit(f"error: could not find {binname}; pass --llama-cpp <path-to-built-llama.cpp> "
                 f"(a tree with build[_cuda]/bin/{binname}) or put it on PATH")
    if a.gpu_layers == "auto":
        if _llama_has_cuda(binpath):
            ngl, why = _auto_ngl(a.model, ctx=a.ctx, reserve_gb=a.reserve_gb,
                                  free_vram_gb=a.free_vram_gb)
        else:
            ngl, why = 0, "selected llama.cpp build has no proven CUDA backend -> CPU only (-ngl 0)"
    else:
        ngl, why = int(a.gpu_layers), f"explicit --gpu-layers {a.gpu_layers}"
    cmd = [binpath, "-m", a.model, "-ngl", str(ngl), "-c", str(a.ctx)]
    if a.threads:
        cmd += ["-t", str(a.threads)]
    cmd += a.rest
    if a.numa:
        import shutil
        if shutil.which("numactl"):

            
            
            cmd = ["numactl", "--interleave=all"] + cmd
        else:
            print("[sasori run] --numa requested but numactl not found; running without it",
                  file=sys.stderr)
    print(f"[sasori run] {why}", file=sys.stderr)
    print(f"[sasori run] exec: {' '.join(cmd)}", file=sys.stderr)
    if a.dry_run:
        return 0
    return subprocess.call(cmd)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sasori", description="sasori ternary quantization toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("quantize", help="quantize an F16 GGUF or HF model to TQ{K}P GGUF")
    q.add_argument("input", help="path to an F16 .gguf or an HF model directory")
    q.add_argument("-o", "--output", required=True, help="destination TQ{K}P .gguf")
    q.add_argument("--K", type=_k_arg, default=3, help="trit planes 1-4 OU 'auto': 3=TQ3P (6.2bpw, "
                   "safe default for math/code/reasoning), 2=TQ2P (4.1bpw, chat/knowledge), 1=TQ1P "
                   "(2.1bpw, lossy), 4=TQ4P (8.25bpw). All at group=256. 'auto' roda o suggest-k "
                   "interno e escolhe K numa unica invocacao (requer HF-dir + --llama-cpp; usa "
                   "--task/--target/--n-prompts abaixo).")
    q.add_argument("--group", type=int, default=256, help="scale group-size: 256 (xhigh, fewest "
                   "bits) / 128 / 64 / 32 (low, finest scales, most bits). Finer g mainly helps K2.")
    q.add_argument("--scale", choices=["f16", "q4k6"], default="f16", help="scale STORAGE: f16 "
                   "(default, K*nsub f16 group scales) or q4k6 (6-bit sub + fp16 super per 256, "
                   "g=32 only: 4.625 bpw at K2 vs 5.0). Same trit codes; only the scale bytes shrink.")
    q.add_argument("--asym", action="store_true", help="asymmetric single-plane offset mu (TQ1PA): a "
                   "per-group f16 mu on top of the f16 scale (wh = alpha*trit + mu) that de-collapses "
                   "the K=1 fit at +16 bits/group (2.0625 -> 2.125 bpw). K=1 / group=256 / f16 only; "
                   "incompatible with --scale q4k6.")
    q.add_argument("--niter", type=int, default=25)
    q.add_argument("--workers", type=int, default=4,
                   help="CPU tensor-quantization workers (default 4; GPU is safely serialized).")
    q.add_argument("--lowrank", action="store_true", help="ALSO emit a low-rank correction adapter "
                   "(sibling `<output>.lora.gguf`): data-free top-r SVD of the residual W-dequant as a "
                   "b9509 LoRA adapter (fp16), summed at runtime via `--lora` as W·x + U(Vᵀx) (scale 1). "
                   "The base GGUF is unchanged. 2-D linears only (not MoE experts). H-free Frobenius LR "
                   "(the H-weighted quality LR is a follow-on).")
    q.add_argument("--lr-rank", type=int, default=128, dest="lr_rank",
                   help="(--lowrank) SVD rank r per adapted linear (default 128).")
    q.add_argument("--device", default=None, help="cuda|cpu (default: cuda if available)")
    q.add_argument("--llama-cpp", default=None, help="llama.cpp path (HF input: for the conversion package)")
    q.add_argument("--ef", action="store_true", help="data-aware error-feedback (GPTQ H-aware) code "
                   "assignment; HF-dir input + direct path only. Same bit format as data-free (same "
                   "ggml type/kernel), only the codes change. Adds a calibration pre-pass.")
    q.add_argument("--hprop", action="store_true", help="(--ef) collect Hessians layer-wise after the "
                   "previous quantized layer has been propagated; infrastructure-only mode.")
    q.add_argument("--ef-map-min", type=float, default=0.90, dest="ef_map_min",
                   help="(--ef) minimum fraction of collected Hessians that must map to GGUF tensors; "
                   "abort rather than silently exporting a partly data-free model (default 0.90).")
    q.add_argument("--ncalib", type=int, default=512, help="(--ef) calibration sequences for H "
                   "(default 512). Regra de receita: EF denso => NCALIB>=512 (R4: std 5.4x menor); "
                   "MoE-EF => >=256/expert (a 32, 93%% dos experts starved = EF nulo).")
    q.add_argument("--calib-seed", type=int, default=0, dest="calib_seed", help="(--ef) calibration sampling seed")
    q.add_argument("--lm-only", action="store_true", dest="lm_only",
                   help="acknowledge that a MULTIMODAL checkpoint will be quantized as its TEXT tower ONLY "
                        "(no mmproj emitted; the conversion package drops the vision/audio tensors). Without "
                        "it, sasori refuses rather than silently producing a text-only GGUF. Generate the "
                        "projector separately with llama.cpp's `convert_hf_to_gguf.py --mmproj`.")
    q.add_argument("--quant-vision", action="store_true", dest="quant_vision",
                   help="HF direct path: also quantize supported vision/projector linears into a sibling "
                   "mmproj GGUF; incompatible with --lm-only.")
    q.add_argument("--rot", action="store_true", help="fuse the deployable rotation 'rotA' (QuaRot "
                   "residual Q + per-head R2, 100%% absorbed into the weights, ZERO inference cost) "
                   "before quantizing; HF-dir input + direct path only. Runs on the STOCK Qwen graph "
                   "(no kernel change). With --ef, H is collected on the ROTATED model. The lm_head "
                   "untie is preserved in the GGUF (distinct output.weight, tie_word_embeddings=False).")
    q.add_argument("--rot-seed", type=int, default=0, dest="rot_seed", help="(--rot) seed for the Haar "
                   "residual Q / head R2 (default 0)")
    q.add_argument("--no-r2", action="store_true", dest="no_r2", help="(--rot) turn OFF the per-head R2 "
                   "(V->O Hadamard); keep only the residual Q")
    q.add_argument("--rot-dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                   help="(--rot) dtype for the rotation pass + gate (default float32 = strict ~1e-4 "
                   "gate; bfloat16/float16 = memory fallback with a looser gate)")
    q.add_argument("--no-rot-gate", action="store_true", dest="no_rot_gate", help="(--rot) skip the "
                   "function-preservation gate (NOT recommended)")
    q.add_argument("--rot-gate-tol", type=float, default=1e-2, dest="rot_gate_tol", help="(--rot) "
                   "max|Δlogit| tolerance for the function-preservation gate (default 1e-2)")
    q.add_argument("--rotb", action="store_true", help="HF direct path: rotA plus the deployable "
                   "down-projection Hadamard-Kronecker rotation; incompatible with --rot/--moe.")
    q.add_argument("--kmap", default=None, help="HF direct path: JSON path or inline map assigning "
                   "K=2/3 per tensor or block; symmetric f16 only.")
    q.add_argument("--moe", action="store_true", help="MoE fold-local INPUT-side expert rotation "
                   "(Ŵ=Q(W·R)·Rᵀ, weight-only): rotate each expert's gate/up/down INPUT basis with a "
                   "DEPLOYABLE structured Hadamard (down_proj 768=256·3 via H_256⊗H_3, gate/up 2048 via "
                   "FWHT-Sylvester), quantize in the ROTATED basis, and apply Rᵀx online in the kernel. "
                   "Router/gate stay F16, UNTOUCHED by construction. HF-dir + direct path only. Incompatible "
                   "with --rot (that is the OUTPUT-side rotA, the -46pp MoE dead-end) and --via-f16. "
                   "See results/runpod-runs/moe-deploy/FASE1-design.md.")
    q.add_argument("--moe-seed", type=int, default=0, dest="moe_seed",
                   help="(--moe) seed for the dim-keyed expert input-side rotation (default 0)")
    q.add_argument("--via-f16", action="store_true", help="HF: go through an F16 GGUF intermediate (old 2-step path) instead of the direct one-pass convert")
    q.add_argument("--f16-out", default=None, help="(--via-f16 only) keep the intermediate F16 GGUF at this path")
    q.add_argument("--keep-f16", action="store_true", help="(--via-f16 only) don't delete the temp F16 GGUF")
    
    q.add_argument("--task", choices=["math", "knowledge", "code"], default="math",
                   help="(--K auto only) target capability for suggest-k (default math)")
    q.add_argument("--target", type=float, default=0.95,
                   help="(--K auto only) target retention R for suggest-k (default 0.95)")
    q.add_argument("--n-prompts", type=int, default=24, dest="n_prompts",
                   help="(--K auto only) number of task prompts for the SQNR probe (default 24)")
    q.set_defaults(func=_cmd_quantize)

    sk = sub.add_parser("suggest-k", help="SUGGEST K (trit planes) from late-activation SQNR before quantizing (auxiliary, does not quantize)")
    sk.add_argument("input", help="HF model directory to probe")
    sk.add_argument("--task", choices=["math", "knowledge", "code"], default="math",
                    help="target capability (selects the calibrated threshold + prompt bank)")
    sk.add_argument("--target", type=float, default=0.95, help="target retention R (default 0.95)")
    sk.add_argument("--device", default=None, help="cuda|cpu (default: cuda if available)")
    sk.add_argument("--n-prompts", type=int, default=24, dest="n_prompts",
                    help="number of task prompts for the SQNR probe (default 24)")
    sk.add_argument("--calib", default=None,
                    help="path to a k_predictor_calib.json (default: packaged PRELIMINARY table)")
    sk.set_defaults(func=_cmd_suggest_k)

    rn = sub.add_parser("run", aliases=["serve"], help="run a TQ{K}P GGUF via llama.cpp, auto-splitting layers across "
                        "GPU+CPU (hybrid offload) to use the whole host")
    rn.add_argument("model", help="path to a sasori TQ{K}P .gguf")
    rn.add_argument("--llama-cpp", default=None, dest="llama_cpp",
                    help="path to a BUILT llama.cpp (a tree with build_cuda/bin or build/bin); "
                    "else llama-cli/llama-server must be on PATH")
    rn.add_argument("--gpu-layers", default="auto", dest="gpu_layers",
                    help="'auto' (default: fill GPU by free VRAM, rest on CPU = hybrid) or an "
                    "explicit N (N=0 CPU-only, N>=n_layers full GPU). Native llama.cpp -ngl.")
    rn.add_argument("-c", "--ctx", type=int, default=0, help="context length; 0/default means "
                    "auto=max(8192, -np*4096) for both `sasori run` and `sasori serve`. "
                    "also sizes the KV-cache reserve in the auto-ngl estimate")
    rn.add_argument("--reserve-gb", type=float, default=1.0, dest="reserve_gb",
                    help="(auto) VRAM headroom in GB reserved for compute buffers ON TOP of the "
                    "KV-cache estimate (default 1.0); raise it if auto over-fills and OOMs")
    rn.add_argument("--free-vram-gb", type=float, default=None, dest="free_vram_gb",
                    help="(auto) override detected free VRAM in GB (also caps GPU use to this much)")
    rn.add_argument("-t", "--threads", type=int, default=None, help="CPU threads for the CPU part. "
                    "Default: llama.cpp picks (all cores) — but on a MULTI-NUMA-NODE host that "
                    "CRATERS decode (measured: tg 1.8 t/s @2 nodes -> 0.47 @4 nodes on an 8-node "
                    "EPYC). Prefer the physical cores of ONE socket/2 adjacent nodes, or use --numa.")
    rn.add_argument("--numa", action="store_true", help="wrap with `numactl --interleave=all` to "
                    "spread model memory across NUMA nodes (helps big models on multi-node servers; "
                    "needs numactl + host NUMA privileges — blocked in some containers)")
    rn.add_argument("--serve", action="store_true", help="launch llama-server instead of llama-cli")
    rn.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="print the chosen -ngl and the exec command, then exit (don't run)")
    rn.set_defaults(func=_cmd_run, rest=[], serve=False)

    return p

def main(argv: list[str] | None = None) -> int:
    p = build_parser()

    raw = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in raw:
        i = raw.index("--")
        raw, passthrough = raw[:i], raw[i + 1:]

    if raw and raw[0] == "serve":
        a, unknown = p.parse_known_args(raw)
        passthrough += unknown
    else:
        a = p.parse_args(raw)
    if getattr(a, "cmd", None) in ("run", "serve"):
        a.rest = passthrough
    if getattr(a, "cmd", None) == "serve":
        a.serve = True
    return a.func(a)

if __name__ == "__main__":
    raise SystemExit(main())
