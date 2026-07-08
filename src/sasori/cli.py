from __future__ import annotations

import argparse
import os
import sys
import tempfile

def _cmd_quantize(a: argparse.Namespace) -> int:
    from .convert import hf_to_f16_gguf, hf_to_tqkp_direct, inject_tqkp

    src = a.input
    if os.path.isdir(src):                               
        if not a.llama_cpp:
            sys.exit("error: HF model input needs --llama-cpp <path-to-llama.cpp> (for the conversion package)")
        if a.via_f16:                                    
            tmp_f16 = a.f16_out or os.path.join(tempfile.gettempdir(), "sasori_f16.gguf")
            hf_to_f16_gguf(src, tmp_f16, a.llama_cpp)
            inject_tqkp(tmp_f16, a.output, K=a.K, group=a.group, niter=a.niter, device=a.device)
            if not a.f16_out and not a.keep_f16:
                os.remove(tmp_f16)
        else:                                            
            hf_to_tqkp_direct(src, a.output, a.llama_cpp, K=a.K, group=a.group, niter=a.niter, device=a.device)
    elif src.endswith(".gguf"):                          
        inject_tqkp(src, a.output, K=a.K, group=a.group, niter=a.niter, device=a.device)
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
    print("   - calibration table is PRELIMINARY (placeholder theta/sigma) unless you ran")
    print("     scripts/calibrate_k_predictor.py on study data; calib_status:")
    print(f"       {r['calib_status']}")
    print("   - SQNR is teacher-forced (a proxy for, not a measurement of, downstream accuracy);")
    print("   - MoE expert tensors (3-D) are NOT probed here, only the attention/MLP Linears —")
    print("     a MoE model's true error may be larger than this SQNR suggests.")
    if r["warning"]:
        print(f"\n  WARNING: {r['warning']}")
    print("\n  This only suggests K; choose it in `sasori quantize ... --K <K>`.\n")
    return 0

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sasori", description="sasori ternary quantization toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("quantize", help="quantize an F16 GGUF or HF model to TQ{K}P GGUF")
    q.add_argument("input", help="path to an F16 .gguf or an HF model directory")
    q.add_argument("-o", "--output", required=True, help="destination TQ{K}P .gguf")
    q.add_argument("--K", type=int, default=3, help="trit planes: 2=TQ2P (4.1bpw), 3=TQ3P (6.2bpw)")
    q.add_argument("--group", type=int, default=256)
    q.add_argument("--niter", type=int, default=25)
    q.add_argument("--device", default=None, help="cuda|cpu (default: cuda if available)")
    q.add_argument("--llama-cpp", default=None, help="llama.cpp path (HF input: for the conversion package)")
    q.add_argument("--via-f16", action="store_true", help="HF: go through an F16 GGUF intermediate (old 2-step path) instead of the direct one-pass convert")
    q.add_argument("--f16-out", default=None, help="(--via-f16 only) keep the intermediate F16 GGUF at this path")
    q.add_argument("--keep-f16", action="store_true", help="(--via-f16 only) don't delete the temp F16 GGUF")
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

    a = p.parse_args(argv)
    return a.func(a)

if __name__ == "__main__":
    raise SystemExit(main())
