import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from sasori.pack import pack_dualplane, unpack_dualplane  
from sasori.reconstruct import quantize_matrix  

OUT, IN, G = 128, 512, 256
torch.manual_seed(1)
W = torch.randn(OUT, IN) * 0.05
W += (torch.rand_like(W) < 0.01) * torch.randn_like(W) * 0.5

dp = quantize_matrix(W, group=G, niter=30)
packed = pack_dualplane(dp)
Wdq = unpack_dualplane(packed, OUT, IN, G).dequantize(torch.float32)     

x = (torch.rand(IN) * 2 - 1).float()
y_ref = (Wdq @ x).numpy().astype("<f4")

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ggml_fixture.bin")
with open(path, "wb") as f:
    f.write(struct.pack("<ii", OUT, IN))
    f.write(packed)
    f.write(x.numpy().astype("<f4").tobytes())
    f.write(y_ref.tobytes())
print(f"ggml fixture {OUT}x{IN} g{G}: packed {len(packed)} B, x {IN}, y_ref {OUT} -> {path}")
