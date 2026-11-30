from __future__ import annotations

import ctypes
import glob
import os

import numpy as np

from .reconstruct import KPlane
from .pack import pack_kplane, unpack_kplane, pack_q4k6, unpack_q4k6

_DEFAULT_GLOBS = tuple(
    g for g in (
        os.environ.get("SASORI_GGML_LIB"),
        os.path.expanduser("~/**/libggml-base.so"),
        "**/libggml-base.so",
    ) if g
)

class _GgmlInitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]

_VD_ARGTYPES = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
]

class KernelProbe:

    def __init__(self, base_so: str, cpu_so: str):
        self.base = ctypes.CDLL(base_so, mode=ctypes.RTLD_GLOBAL)
        self.cpu = ctypes.CDLL(cpu_so, mode=ctypes.RTLD_GLOBAL)
        
        self.base.ggml_init.argtypes = [_GgmlInitParams]
        self.base.ggml_init.restype = ctypes.c_void_p
        self.base.ggml_init(_GgmlInitParams(16, None, True))
        if hasattr(self.cpu, "ggml_cpu_init"):
            self.cpu.ggml_cpu_init()
        for fn in ("quantize_row_q8_K_ref", "dequantize_row_q8_K"):
            getattr(self.base, fn).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong]

    @classmethod
    def autoload(cls, cpu_variant: str = "haswell") -> "KernelProbe":
        base = None
        for g in _DEFAULT_GLOBS:
            hits = glob.glob(g, recursive=True)
            if hits:
                base = max(hits, key=os.path.getmtime)   
                break
        if base is None:
            raise FileNotFoundError("libggml-base.so not found; pass paths explicitly")
        cpu = os.path.join(os.path.dirname(base), f"libggml-cpu-{cpu_variant}.so")
        if not os.path.exists(cpu):

            cands = (glob.glob(os.path.join(os.path.dirname(base), "libggml-cpu-*.so"))
                     or glob.glob(os.path.join(os.path.dirname(base), "libggml-cpu*.so")))
            if not cands:
                raise FileNotFoundError("no libggml-cpu*.so beside libggml-base.so")
            cpu = cands[0]
        return cls(base, cpu)

    def _q8(self, y: np.ndarray):

        yf = np.ascontiguousarray(y, dtype=np.float32)
        nb = (len(yf) + 255) // 256
        buf = ctypes.create_string_buffer(nb * 292 + 256)
        self.base.quantize_row_q8_K_ref(yf.ctypes.data, buf, len(yf))
        return buf

    def dequant(self, sym: str, packed: bytes, n: int) -> np.ndarray:
        fn = getattr(self.base, f"dequantize_row_{sym}")
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong]
        out = (ctypes.c_float * n)()
        fn(packed, out, n)
        return np.ctypeslib.as_array(out).copy()

    def vec_dot(self, sym: str, packed_w: bytes, q8buf, n: int, avx2: bool = True) -> float:
        name = f"ggml_vec_dot_{sym}_q8_K" + ("" if avx2 else "_generic")
        fn = getattr(self.cpu, name)
        fn.argtypes = _VD_ARGTYPES
        fn.restype = None
        w = ctypes.create_string_buffer(bytes(packed_w), len(packed_w))
        s = ctypes.c_float(0.0)
        fn(n, ctypes.byref(s), 0, w, 0, ctypes.cast(q8buf, ctypes.c_void_p), 0, 1)
        return s.value

    def check_kplane(self, kp: KPlane, activations: np.ndarray, rtol: float = 1e-4,
                     scale_fmt: str = "f16") -> dict:
        from .ggml_types import BY_KG, BY_KGA, BY_KGF

        out, inn = kp.shape
        if scale_fmt == "q4k6":
            sym = BY_KGF[(kp.K, kp.group, "q4k6")].name.lower()       
            packed = pack_q4k6(kp)
            ref_deq = unpack_q4k6(packed, out, inn, kp.K, kp.group).dequantize().numpy()
        elif scale_fmt == "asym":
            sym = BY_KGA[(kp.K, kp.group)].name.lower()               
            packed = pack_kplane(kp)
            
            ref_deq = unpack_kplane(packed, out, inn, kp.group, kp.K, asym=True).dequantize().numpy()
        else:
            sym = BY_KG[(kp.K, kp.group)].name.lower()                
            packed = pack_kplane(kp)
            
            ref_deq = unpack_kplane(packed, out, inn, kp.group, kp.K).dequantize().numpy()
        q8 = self._q8(activations)
        W = self.dequant(sym, packed, out * inn).reshape(out, inn)
        deq_err = float(np.abs(W - ref_deq).max())
        yq = self.dequant("q8_K", q8, inn)
        bpb = len(packed) // out
        worst_avx = worst_sc = 0.0
        for r in range(out):
            row = packed[r * bpb:(r + 1) * bpb]
            ref = float(W[r] @ yq)
            sa = self.vec_dot(sym, row, q8, inn, avx2=True)
            ss = self.vec_dot(sym, row, q8, inn, avx2=False)
            scale = abs(ref) + 1e-6
            worst_avx = max(worst_avx, abs(sa - ref) / scale)
            worst_sc = max(worst_sc, abs(ss - ref) / scale)
        assert deq_err == 0.0, f"dequant not bit-exact: {deq_err}"
        assert worst_sc < rtol and worst_avx < rtol, f"vec_dot drift: avx={worst_avx} scalar={worst_sc}"
        return {"dequant_max_abs": deq_err, "avx2_rel": worst_avx, "scalar_rel": worst_sc}
