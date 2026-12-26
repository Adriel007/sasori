#!/usr/bin/env python3
"""The research scripts in this folder contain the absolute path of the VM they ran on.
Run once to point them at your own working directory:  python3 relocate.py /path/to/work"""
import pathlib
import sys

OLD = "/home/antigravity/sasori_research"
if len(sys.argv) != 2:
    sys.exit(__doc__)
new = str(pathlib.Path(sys.argv[1]).resolve())
here = pathlib.Path(__file__).resolve().parent
for sub in ("fastquant", "quantize", "eval"):
    for f in sorted((here / sub).iterdir()):
        if f.is_file():
            text = f.read_text(errors="surrogateescape")
            if OLD in text:
                f.write_text(text.replace(OLD, new), errors="surrogateescape")
                print("updated", f.relative_to(here))
