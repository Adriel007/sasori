from __future__ import annotations

import queue
import threading
from typing import Iterator

from .reconstruct import DualPlane, quantize_matrix
from .stream import PassThrough, QuantTask, iter_tasks

__all__ = ["quantize_stream", "quantize_checkpoint"]

_SENTINEL = object()

def quantize_stream(tasks, group: int = 128, niter: int = 50, lam: float = 1e-2,
                    outlier_frac: float = 0.0, prefetch: int = 4) -> Iterator[tuple]:
    q: queue.Queue = queue.Queue(maxsize=max(1, prefetch))
    err: list[BaseException] = []

    def producer():
        try:
            for t in tasks:
                q.put(t)
        except BaseException as e:                       
            err.append(e)
        finally:
            q.put(_SENTINEL)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    while True:
        t = q.get()
        if t is _SENTINEL:
            break
        if isinstance(t, QuantTask):
            dp = quantize_matrix(t.weight, group=group, niter=niter, lam=lam, outlier_frac=outlier_frac)
            yield (t.name, t.expert, dp)
        elif isinstance(t, PassThrough):
            yield (t.name, None, t.tensor)
        else:
            raise TypeError(f"unexpected task type {type(t)}")
    th.join()
    if err:
        raise err[0]

def quantize_checkpoint(path, group: int = 128, niter: int = 50, lam: float = 1e-2,
                        outlier_frac: float = 0.0, prefetch: int = 4) -> Iterator[tuple]:
    yield from quantize_stream(iter_tasks(path), group=group, niter=niter, lam=lam,
                               outlier_frac=outlier_frac, prefetch=prefetch)
