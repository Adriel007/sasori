import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from sasori.pack import pack_dualplane, unpack_dualplane  
from sasori.reconstruct import quantize_matrix  

OUT, IN, G = 128, 256, 64
torch.manual_seed(0)
W = torch.randn(OUT, IN) * 0.05
W += (torch.rand_like(W) < 0.01) * torch.randn_like(W) * 0.5

dp = quantize_matrix(W, group=G, niter=30)
packed = pack_dualplane(dp)                                    
ref = unpack_dualplane(packed, OUT, IN, G).dequantize(torch.float32).numpy().astype("<f4")

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixture.bin")
with open(path, "wb") as f:
    f.write(struct.pack("<iii", OUT, IN, G))
    f.write(packed)
    f.write(ref.tobytes())
print(f"fixture {OUT}x{IN} g{G}: packed {len(packed)} B, ref {ref.size} floats -> {path}")
