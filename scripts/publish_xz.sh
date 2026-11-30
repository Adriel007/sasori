#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
usage: publish_xz.sh [--compressor xz|zstd] <hf-repo> <model.gguf> [path-in-repo]

Compress a GGUF, verify a decompressed MD5 round-trip, and upload the compressed
artifact to Hugging Face. The documented argument order is repository first.
The legacy <model.gguf> <hf-repo> order remains accepted for compatibility.
EOF
}

COMPRESSOR=xz
while [[ $# -gt 0 ]]; do
  case "$1" in
    --compressor)
      COMPRESSOR="${2:?error: --compressor needs xz or zstd}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --*)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *) break ;;
  esac
done

[[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }

if [[ -f "$1" ]]; then
  MODEL="$1"
  REPO="$2"
else
  REPO="$1"
  MODEL="$2"
fi
DEST="${3:-}"

[ -f "$MODEL" ] || { echo "error: GGUF not found: $MODEL" >&2; exit 2; }
case "$COMPRESSOR" in
  xz)
    command -v xz >/dev/null || { echo "error: xz is required" >&2; exit 2; }
    EXT=xz
    ;;
  zstd)
    command -v zstd >/dev/null || { echo "error: zstd is required" >&2; exit 2; }
    EXT=zst
    ;;
  *)
    echo "error: unsupported compressor '$COMPRESSOR' (expected xz or zstd)" >&2
    exit 2
    ;;
esac
DEST="${DEST:-$(basename "$MODEL").$EXT}"

if command -v hf >/dev/null; then
  HF=(hf)
  hf auth whoami >/dev/null || { echo "error: HF token is not configured" >&2; exit 2; }
elif command -v huggingface-cli >/dev/null; then
  HF=(huggingface-cli)
  huggingface-cli whoami >/dev/null || { echo "error: HF token is not configured" >&2; exit 2; }
else
  echo "error: hf (or legacy huggingface-cli) is required" >&2; exit 2
fi

OUT="${MODEL}.${EXT}"
case "$COMPRESSOR" in
  xz)
    xz -6 -T"$(nproc)" -k -f "$MODEL"
    ;;
  zstd)
    zstd -19 -T0 -k -f -o "$OUT" "$MODEL"
    ;;
esac
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
case "$COMPRESSOR" in
  xz) xz -d -c "$OUT" > "$TMP/roundtrip.gguf" ;;
  zstd) zstd -d -q -c "$OUT" > "$TMP/roundtrip.gguf" ;;
esac
SOURCE_MD5="$(md5sum "$MODEL" | awk '{print $1}')"
ROUNDTRIP_MD5="$(md5sum "$TMP/roundtrip.gguf" | awk '{print $1}')"
test "$SOURCE_MD5" = "$ROUNDTRIP_MD5" || {
  echo "error: $COMPRESSOR round-trip hash mismatch" >&2; exit 1;
}
"${HF[@]}" upload "$REPO" "$OUT" "$DEST"
echo "published $OUT -> $REPO/$DEST ($COMPRESSOR round-trip md5=$SOURCE_MD5)"
