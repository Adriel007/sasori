

import os, sys

_root = sys.argv[1] if len(sys.argv) > 1 else "/root/llama.cpp"
M = _root if _root.endswith(".cu") else os.path.join(_root, "ggml/src/ggml-cuda/mmvq.cu")
if not os.path.isfile(M):
    sys.exit(f"FATAL: {M} not found -- pass the llama.cpp root as argv[1] (no silent skip: without this "
             f"fix mul_mat_id aborts on TQ types under -ngl 99)")
src=open(M).read()
MARK="sasori: no mmvq for MoE ternary"
if MARK in src:
    print("ALREADY_PATCHED"); sys.exit(0)
sig="int get_mmvq_mmid_max_batch(ggml_type type, int cc) {\n"
if sig not in src:
    print("SIG_NOT_FOUND"); sys.exit(1)
ins=("    // "+MARK+": these types have no mmvq/mmid kernel; force dequant->cuBLAS for mul_mat_id,\n"
     "    // mirroring ggml_cuda_should_use_mmvq. Without this the MoE decode calls mul_mat_vec_q with a\n"
     "    // TQ type and mmvq.cu GGML_ABORTs. should_use_mmq is already false for TQ, so cuBLAS path is taken.\n"
     "    switch (type) {\n"
     "        case GGML_TYPE_TQ1P:  case GGML_TYPE_TQ2P:  case GGML_TYPE_TQ3P:\n"
     "        case GGML_TYPE_TQ4P:  case GGML_TYPE_TQ1P_G32:  case GGML_TYPE_TQ1P_G64:\n"
     "        case GGML_TYPE_TQ1P_G128:  case GGML_TYPE_TQ2P_G32:  case GGML_TYPE_TQ2P_G64:\n"
     "        case GGML_TYPE_TQ2P_G128:  case GGML_TYPE_TQ3P_G32:  case GGML_TYPE_TQ3P_G64:\n"
     "        case GGML_TYPE_TQ3P_G128:  case GGML_TYPE_TQ4P_G32:  case GGML_TYPE_TQ4P_G64:\n"
     "        case GGML_TYPE_TQ4P_G128:  case GGML_TYPE_TQ1P_Q4K6:  case GGML_TYPE_TQ2P_Q4K6:\n"
     "        case GGML_TYPE_TQ3P_Q4K6:\n"
     "            return 0;\n"
     "        default: break;\n"
     "    }\n")
src=src.replace(sig, sig+ins, 1)
open(M,"w").write(src)
print("PATCHED_OK")
