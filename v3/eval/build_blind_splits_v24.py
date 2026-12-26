#!/usr/bin/env python3
"""Build Phase 14 blind evaluation corpora with strict blindness.

Fetches three orthogonal unseen corpora from Hugging Face Datasets Server,
stopping as soon as UTF-8 bytes exceed 300,000 per corpus.

STRICT BLINDNESS:
- Never prints, logs, or saves any document text, excerpts, titles, or token strings.
- Only outputs aggregate statistics and SHA-256 checksums.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import requests
from tokenizers import Tokenizer

OUT_DIR = Path("/home/antigravity/sasori_research/results/v2_4_final")
TOKENIZER_PATH = Path("/home/antigravity/sasori_research/models/qwen2.5-1.5b/tokenizer.json")
TARGET_BYTES = 300_000
MIN_TOKENS = 16_384
PAGE_LENGTH = 100
MAX_PAGES = 20
TIMEOUT_S = 60

SPECS: list[dict[str, Any]] = [
    {
        "name": "arxiv_stem_blind",
        "dataset": "ccdv/arxiv-summarization",
        "config": "document",
        "split": "test",
        "field": "article",
        "strip": True,
        "min_chars": 500,
        "max_chars": 40_000,
        "min_docs": 8,
    },
    {
        "name": "code_clean_blind",
        "dataset": "codeparrot/codeparrot-clean-valid",
        "config": "default",
        "split": "train",
        "field": "content",
        "strip": False,
        "min_chars": 300,
        "max_chars": 15_000,
        "min_docs": 20,
    },
    {
        "name": "cc_news_blind",
        "dataset": "vblagoje/cc_news",
        "config": "plain_text",
        "split": "train",
        "field": "text",
        "strip": True,
        "min_chars": 300,
        "max_chars": 15_000,
        "min_docs": 1,
    },
]


def compute_stats(text: str, tokenizer: Tokenizer) -> dict[str, Any]:
    raw_bytes = text.encode("utf-8")
    n_bytes = len(raw_bytes)
    n_chars = len(text)
    if n_chars == 0:
        raise ValueError("Empty corpus text")
    ascii_count = sum(1 for c in text if ord(c) < 128)
    printable_count = sum(1 for c in text if c.isprintable() or c in "\n\r\t")
    alpha_count = sum(1 for c in text if c.isalpha())
    alnum_count = sum(1 for c in text if c.isalnum())
    enc = tokenizer.encode(text, add_special_tokens=False)
    n_tokens = len(enc.ids)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "bytes_utf8": n_bytes,
        "chars": n_chars,
        "qwen25_token_count": n_tokens,
        "ascii_ratio": round(ascii_count / n_chars, 6),
        "printable_ratio": round(printable_count / n_chars, 6),
        "alpha_ratio": round(alpha_count / n_chars, 6),
        "alnum_ratio": round(alnum_count / n_chars, 6),
        "sha256": sha,
    }


def fetch_corpus(spec: dict[str, Any], tokenizer: Tokenizer, session: requests.Session) -> dict[str, Any]:
    dataset = spec["dataset"]
    config = spec["config"]
    split = spec["split"]
    field = spec["field"]
    do_strip = spec["strip"]
    min_chars = spec["min_chars"]
    max_chars = spec["max_chars"]

    urls: list[str] = []
    docs: list[str] = []
    bytes_so_far = 0
    rows_scanned = 0
    rows_skipped = 0
    rows_truncated = 0

    for page in range(MAX_PAGES):
        offset = page * PAGE_LENGTH
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}"
            f"&offset={offset}&length={PAGE_LENGTH}"
        )
        urls.append(url)
        try:
            resp = session.get(url, timeout=TIMEOUT_S)
        except requests.RequestException as exc:
            raise RuntimeError(f"HTTP request failed for {spec['name']} offset={offset}: {type(exc).__name__}") from exc

        if resp.status_code != 200:
            raise RuntimeError(
                f"Non-200 HTTP status for {spec['name']} offset={offset}: status={resp.status_code}"
            )

        payload = resp.json()
        rows = payload.get("rows")
        if not isinstance(rows, list) or len(rows) == 0:
            break

        for entry in rows:
            rows_scanned += 1
            row = entry.get("row", {}) if isinstance(entry, dict) else {}
            val = row.get(field)
            if not isinstance(val, str):
                rows_skipped += 1
                continue
            text = val.strip() if do_strip else val
            check_len = len(text) if do_strip else len(text.strip())
            if check_len < min_chars or len(text) < min_chars:
                rows_skipped += 1
                continue
            if len(text) > max_chars:
                text = text[:max_chars]
                rows_truncated += 1

            sep_bytes = 2 if docs else 0
            doc_bytes = len(text.encode("utf-8"))
            docs.append(text)
            bytes_so_far += sep_bytes + doc_bytes
            if bytes_so_far > TARGET_BYTES:
                break

        if bytes_so_far > TARGET_BYTES:
            break
        if len(rows) < PAGE_LENGTH:
            break

    if bytes_so_far <= TARGET_BYTES:
        raise RuntimeError(
            f"Corpus {spec['name']} stopped below target bytes: {bytes_so_far} <= {TARGET_BYTES}"
        )
    if len(docs) < spec["min_docs"]:
        raise RuntimeError(
            f"Corpus {spec['name']} has too few docs: {len(docs)} < {spec['min_docs']}"
        )

    joined = "\n\n".join(docs)
    raw_bytes = joined.encode("utf-8")
    if len(raw_bytes) != bytes_so_far:
        raise AssertionError("Byte count mismatch")

    stats = compute_stats(joined, tokenizer)
    if stats["qwen25_token_count"] < MIN_TOKENS:
        raise RuntimeError(
            f"Corpus {spec['name']} token count below {MIN_TOKENS}: {stats['qwen25_token_count']}"
        )

    txt_path = OUT_DIR / f"{spec['name']}.txt"
    meta_path = OUT_DIR / f"{spec['name']}_meta.json"

    txt_path.write_bytes(raw_bytes)

    meta: dict[str, Any] = {
        "name": spec["name"],
        "urls": urls,
        "dataset": dataset,
        "config": config,
        "split": split,
        "field": field,
        "strip": do_strip,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "doc_count": len(docs),
        "rows_scanned": rows_scanned,
        "rows_skipped": rows_skipped,
        "rows_truncated": rows_truncated,
        **stats,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "blindness_note": (
            "Fetched sequentially until UTF-8 bytes > 300000; joined with '\\n\\n'. "
            "Do NOT read, inspect, calibrate, or tune on this file. Final locked llama-perplexity only."
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    session = requests.Session()
    session.headers.update({"User-Agent": "sasori-phase14-blind-fetcher/1.0"})

    results = []
    for spec in SPECS:
        meta = fetch_corpus(spec, tokenizer, session)
        results.append(meta)
        print(
            json.dumps(
                {
                    "name": meta["name"],
                    "doc_count": meta["doc_count"],
                    "rows_scanned": meta["rows_scanned"],
                    "rows_skipped": meta["rows_skipped"],
                    "rows_truncated": meta["rows_truncated"],
                    "bytes_utf8": meta["bytes_utf8"],
                    "chars": meta["chars"],
                    "qwen25_token_count": meta["qwen25_token_count"],
                    "ascii_ratio": meta["ascii_ratio"],
                    "printable_ratio": meta["printable_ratio"],
                    "alpha_ratio": meta["alpha_ratio"],
                    "alnum_ratio": meta["alnum_ratio"],
                    "sha256": meta["sha256"],
                    "pages_fetched": len(meta["urls"]),
                }
            )
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
