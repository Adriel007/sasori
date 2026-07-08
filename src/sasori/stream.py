from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterator

import torch
from safetensors import safe_open

__all__ = ["QuantTask", "PassThrough", "iter_tasks", "shard_map"]

_ROUTER = ("gate", "router", "gating")
_EXPERTS = ("gate_up_proj", "down_proj", "gate_proj", "up_proj")
_SKIP_SUBSTR = ("lm_head", "embed_tokens", "embed", "wte", "rotary")

@dataclass
class QuantTask:
    name: str
    expert: int | None
    weight: torch.Tensor          

@dataclass
class PassThrough:
    name: str
    tensor: torch.Tensor

def _module_leaf(name: str) -> str:
    parts = name.split(".")
    return parts[-2] if parts[-1] == "weight" else parts[-1]

def shard_map(path: str | os.PathLike) -> dict[str, str]:
    path = str(path)
    if os.path.isfile(path):
        with safe_open(path, framework="pt") as f:
            return {k: path for k in f.keys()}
    idx = next((os.path.join(path, f) for f in os.listdir(path)
                if f.endswith(".safetensors.index.json")), None)
    if idx:
        wm = json.load(open(idx))["weight_map"]
        return {k: os.path.join(path, v) for k, v in wm.items()}
    out: dict[str, str] = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            fp = os.path.join(path, f)
            with safe_open(fp, framework="pt") as h:
                out.update({k: fp for k in h.keys()})
    return out

def _is_skip(name: str, leaf: str) -> bool:
    return leaf in _ROUTER or any(s in name for s in _SKIP_SUBSTR)

def iter_tasks(path: str | os.PathLike, min_dim: int = 64) -> Iterator[QuantTask | PassThrough]:
    smap = shard_map(path)
    by_shard: dict[str, list[str]] = {}                      
    for name, shard in smap.items():
        by_shard.setdefault(shard, []).append(name)
    for shard, names in by_shard.items():
        with safe_open(shard, framework="pt") as f:
            for name in names:
                sl = f.get_slice(name)
                shape = tuple(sl.get_shape())
                leaf = _module_leaf(name)
                if _is_skip(name, leaf):
                    yield PassThrough(name, f.get_tensor(name))
                elif len(shape) == 2 and name.endswith(".weight") and min(shape) >= min_dim:
                    yield QuantTask(name, None, f.get_tensor(name))
                elif len(shape) == 3 and "experts" in name and leaf in _EXPERTS:
                    for e in range(shape[0]):
                        yield QuantTask(name, e, sl[e])      
                else:
                    yield PassThrough(name, f.get_tensor(name))
