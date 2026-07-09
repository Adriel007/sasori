import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from sasori.pack import bytes_per_block_k, pack_kplane, unpack_kplane  
from sasori.reconstruct import quantize_matrix_k  

OUT, IN, G = 64, 512, 256
torch.manual_seed(0)
W = torch.randn(OUT, IN) * 0.05
W += (torch.rand_like(W) < 0.01) * torch.randn_like(W) * 0.5

for K in (1, 2, 3, 4):
    kp = quantize_matrix_k(W, K, group=G, niter=30)
    packed = pack_kplane(kp)
    ref = unpack_kplane(packed, OUT, IN, G, K).dequantize(torch.float32).numpy().astype("<f4")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"fixture_k{K}.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<iiii", OUT, IN, G, K))
        f.write(packed)
        f.write(ref.tobytes())
    print(f"fixture K={K} {OUT}x{IN} g{G}: packed {len(packed)} B (bpb {bytes_per_block_k(G, K)}), "
          f"ref {ref.size} floats -> {path}")
