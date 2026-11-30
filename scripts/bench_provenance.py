import hashlib
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RECIPE_MIN_NCALIB = 512

NCALIB_NA = "n/a"

NCALIB_ALIASES = ("ncalib", "n_calib", "ncalib_H", "ncalib_attn")

NCALIB_AMBIGUOUS = ("n_corpus",)

NCALIB_SCOPED = ("ncalib_full_experts",)

BITS_PER_TRIT = {"info": math.log2(3), "codec3": 1.6, "packed": 2.0}
BPW_CONVENTIONS = ("info", "codec3", "packed", "artifact")

NOT_NCALIB = ("seed_calib", "calib_seed", "calib", "calib_set", "corpus_calib_H")

REQUIRED_KEYS = ("ncalib", "commit", "backend")

SOLVER_REFIT_DEFAULT = True

IDENTITY_KEYS = ("model", "arm", "arms", "seed", "seeds", "ncalib", "ncalib_full_experts",
                 "commit", "K", "group", "limit", "task", "backend", "rot", "ef")

BACKEND_TORCH = "torch"                       
BACKEND_FAKEQUANT = "torch/fake-quant"        
BACKEND_GGUF = "gguf/llama-server"            
BACKEND_GGUF_CLI = "gguf/llama-cli"
BACKEND_CPU_KERNEL = "cpu/kernel-bench"       
BACKEND_GPU_KERNEL = "gpu/kernel-bench"
BACKEND_ANALYSIS = "analysis/no-eval"         
KNOWN_BACKENDS = (BACKEND_TORCH, BACKEND_FAKEQUANT, BACKEND_GGUF, BACKEND_GGUF_CLI,
                  BACKEND_CPU_KERNEL, BACKEND_GPU_KERNEL, BACKEND_ANALYSIS)

class ProvenanceError(RuntimeError):
    pass

def _declared_commit():
    v = os.environ.get("BENCH_COMMIT", "").strip()
    return f"{v}-declared" if v else "unknown"

def git_commit(root=ROOT):
    try:
        sha = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=15)
        if sha.returncode != 0:
            return _declared_commit()
        h = sha.stdout.strip()
        st = subprocess.run(["git", "-C", root, "status", "--porcelain"],
                            capture_output=True, text=True, timeout=15)
        return h + ("-dirty" if st.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return _declared_commit()

def canonical_ncalib(meta):
    for k in NCALIB_ALIASES:
        v = meta.get(k)
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            return v, k
        if isinstance(v, str) and v.strip().isdigit():
            return int(v), k
    return None, None

_EF_NAMES = ("ef", "fullh", "fullh_lsh", "diagh")

def _tokens(v):
    if isinstance(v, (list, tuple, set)):
        out = []
        for x in v:
            out.extend(_tokens(x))
        return out
    if isinstance(v, str):
        return [t for t in v.replace(",", " ").lower().split() if t]
    return []

def uses_ef(meta):
    if isinstance(meta.get("ef"), bool):
        return meta["ef"]
    if isinstance(meta.get("ncalib_below_recipe"), bool):
        return True          
    for k in ("arm", "arms", "label", "method", "methods"):
        for t in _tokens(meta.get(k)):
            if t in _EF_NAMES or t.startswith("fullh") or "ef" in t.split("_"):
                return True
    return False

def run_tag():
    return os.environ.get("RUN_TAG", "").strip()

def tag_path(path):
    rt = run_tag()
    if not rt:
        return path
    d, b = os.path.split(path)
    return path if b.startswith(rt + "_") else os.path.join(d, f"{rt}_{b}")

def embedding_params(vocab, hidden, *, tied):
    return int(vocab) * int(hidden) * (1 if tied else 2)

def f_max_sub2(bits_per_quant_weight):
    b = float(bits_per_quant_weight)
    if b >= 2.0:
        return 0.0                      
    return (2.0 - b) / (16.0 - b)

def artifact_bpw(*, n_quant, bpw_quant, n_fp16=0, n_fp32=0, n_int8=0, bits_extra=0.0):
    n_total = int(n_quant) + int(n_fp16) + int(n_fp32) + int(n_int8)
    if n_total <= 0:
        raise ProvenanceError("artifact_bpw: n_total = 0 — nada a contabilizar")
    bits = (int(n_quant) * float(bpw_quant) + int(n_fp16) * 16.0
            + int(n_fp32) * 32.0 + int(n_int8) * 8.0 + float(bits_extra))
    return round(bits / n_total, 4)

def bpw_report(*, K=None, group=None, asym=False, n_quant=None, n_fp16=0, n_fp32=0,
               bpw_quant=None, artifact_path=None, note=None,
               scale_bits=16, rowmax_bits=0, in_features=None, entropy_bits=None):
    out = {"convention_note": note or
           "info=log2(3) NAO realizavel por nenhum formato do projeto; codec3=1,6 (bit-exato); "
           "packed=2,0 (o que o kernel le); artifact=bytes/params do modelo INTEIRO (inclui "
           "embedding e lm_head em F16, que NAO sao quantizados)"}
    if entropy_bits is not None and (K is None or group is None):
        raise ProvenanceError("bpw_report: entropy_bits exige K e group (o termo de escalas "
                              "depende dos dois, igual as outras convencoes)")
    if K is not None and group is not None:
        n_scales = int(K) + (1 if asym else 0)
        if rowmax_bits and in_features is None:
            raise ProvenanceError("bpw_report: rowmax_bits>0 (scale_dtype=int8) exige in_features "
                                  "explicito -- bits de escala por peso dependem da linha, nao "
                                  "adivinhar")
        bits_escala_peso = float(scale_bits) / int(group)
        if rowmax_bits:
            bits_escala_peso += float(rowmax_bits) / int(in_features)
        for conv, b in BITS_PER_TRIT.items():
            out[f"bpw_matrix_{conv}"] = round(int(K) * b + n_scales * bits_escala_peso, 4)
        if entropy_bits is not None:
            out["bpw_matrix_entropia"] = round(float(entropy_bits) + n_scales * bits_escala_peso, 4)
    if bpw_quant is None and K is not None and group is not None:
        bpw_quant = out.get("bpw_matrix_packed")          
    if n_quant is not None and bpw_quant is not None:
        out["bpw_artifact"] = artifact_bpw(n_quant=n_quant, bpw_quant=bpw_quant,
                                           n_fp16=n_fp16, n_fp32=n_fp32)
        out["bpw_artifact_basis"] = {"n_quant": int(n_quant), "bpw_quant": round(float(bpw_quant), 4),
                                     "n_fp16": int(n_fp16), "n_fp32": int(n_fp32)}
        tot = int(n_quant) + int(n_fp16) + int(n_fp32)
        out["frac_fp16"] = round(int(n_fp16) / tot, 4) if tot else None
        out["f_max_sub2_for_this_b"] = round(f_max_sub2(bpw_quant), 5)
    if artifact_path:
        try:
            out["file_bytes"] = os.path.getsize(artifact_path)
        except OSError:
            out["file_bytes"] = None
    return out

def finalize_meta(meta, *, ncalib=None, backend=None, ef=None, extra=None, root=ROOT):
    if not isinstance(meta, dict):
        raise ProvenanceError("bench sem dict `_meta`: provenance impossível")

    have, src = canonical_ncalib(meta)
    if ncalib == NCALIB_NA:
        meta["ncalib"] = NCALIB_NA
    elif ncalib is not None:
        if have is not None and src == "ncalib" and int(ncalib) != have:
            raise ProvenanceError(
                f"ncalib contraditório: _meta.ncalib={have} mas o runner passou {ncalib}")
        meta["ncalib"] = int(ncalib)
    elif have is not None:
        meta["ncalib"] = have                      
        if src != "ncalib":
            meta["ncalib_source_key"] = src

    if backend is not None:
        meta["backend"] = backend
    if meta.get("backend") in (None, ""):
        raise ProvenanceError(
            "`backend` ausente — numerador e denominador de backends diferentes já produziram "
            f"veredito errado neste repo. Declare um de {KNOWN_BACKENDS}")
    if meta["backend"] not in KNOWN_BACKENDS:
        print(f"[provenance] AVISO: backend '{meta['backend']}' fora do vocabulário {KNOWN_BACKENDS}",
              file=sys.stderr, flush=True)

    meta.setdefault("commit", git_commit(root))
    if extra:
        meta.update(extra)

    
    
    meta.setdefault("solver_refit", SOLVER_REFIT_DEFAULT)

    if ef is not None:

        
        meta["ef"] = bool(ef)
    is_ef = uses_ef(meta) if ef is None else bool(ef)
    nc = meta.get("ncalib")
    if nc is None:
        raise ProvenanceError(
            "`ncalib` ausente e não inferível — foi exatamente o que tornou o incidente NCALIB "
            f"invisível por 8 dias. Passe ncalib=<N>, ou ncalib={NCALIB_NA!r} se o artefato "
            "genuinamente não passa por calibração (microbench de kernel, round-trip de pack).")
    if nc == NCALIB_NA:
        if is_ef:
            raise ProvenanceError(f"braço com EF não pode ter ncalib={NCALIB_NA!r}: o EF consome H")
    elif is_ef and nc < RECIPE_MIN_NCALIB:
        meta["ncalib_below_recipe"] = True
        print(f"[provenance] *** AVISO LOUD *** EF com ncalib={nc} < {RECIPE_MIN_NCALIB} "
              "(receita de produto desde 97f543b). O número resultante é PISO, não estimativa "
              "central — ver docs/plans/ncalib-rebaseline.md §2.2.", file=sys.stderr, flush=True)
    elif is_ef:
        meta["ncalib_below_recipe"] = False

    missing = [k for k in REQUIRED_KEYS if meta.get(k) in (None, "")]
    if missing:
        raise ProvenanceError(f"`_meta` sem chaves canônicas: {missing}")
    return meta

def identity(meta):
    return {k: meta[k] for k in IDENTITY_KEYS if k in meta}

def _load_meta(path, meta_key="_meta"):
    try:
        with open(path) as f:
            return (json.load(f) or {}).get(meta_key) or {}
    except (OSError, ValueError):
        return {}

def dump_bench(path, record, *, ncalib=None, backend=None, ef=None, extra=None,
               meta_key="_meta", indent=1, root=ROOT):
    if not isinstance(record, dict):
        raise ProvenanceError("record de bench tem de ser dict")
    meta = record.get(meta_key)
    if meta is None:
        meta = record[meta_key] = {}
    finalize_meta(meta, ncalib=ncalib, backend=backend, ef=ef, extra=extra, root=root)

    path = tag_path(path)
    new = json.dumps(record, indent=indent, default=str)
    if os.path.exists(path):
        old_id, new_id = identity(_load_meta(path, meta_key)), identity(meta)
        if old_id != new_id:
            diff = sorted(set(old_id) | set(new_id))
            diff = [f"{k}: {old_id.get(k)!r} -> {new_id.get(k)!r}" for k in diff
                    if old_id.get(k) != new_id.get(k)]
            if os.environ.get("DS_ALLOW_OVERWRITE") != "1":
                raise ProvenanceError(
                    "COLISÃO DE BASENAME — o arquivo existente foi produzido por outra célula:\n  "
                    + f"{path}\n  " + "\n  ".join(diff)
                    + "\nUse RUN_TAG/DS_OUT_TAG distinto por célula (o contraste within-run é o "
                      "produto do lote) ou DS_ALLOW_OVERWRITE=1 se a perda for intencional.")
            print(f"[provenance] AVISO: sobrescrevendo {path} com identidade diferente "
                  f"(DS_ALLOW_OVERWRITE=1): {diff}", file=sys.stderr, flush=True)
        elif hashlib.sha256(new.encode()).hexdigest() != _sha256_file(path):
            print(f"[provenance] AVISO: re-run da MESMA célula sobrescreve {path} "
                  "(identidade igual, conteúdo diferente)", file=sys.stderr, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(new)
    return path

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
