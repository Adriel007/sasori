from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class TritType:

    name: str
    ggml_id: int
    K: int
    qk: int = 256
    g: int = 256
    scale_fmt: str = "f16"   
    asym: bool = False       

    @property
    def nsub(self) -> int:
        return self.qk // self.g

    def block_bytes(self) -> int:
        planes = self.K * (self.qk // 4)
        if self.scale_fmt == "q4k6":
            return planes + self.K * self.nsub + self.K * 2
        total = planes + self.K * self.nsub * 2
        if self.asym:                                        
            total += self.K * self.nsub * 2
        return total

    @property
    def bpw(self) -> float:
        return self.block_bytes() * 8 / self.qk

TQ2P = TritType("TQ2P", 42, 2)
TQ3P = TritType("TQ3P", 43, 3)
TQ1P = TritType("TQ1P", 44, 1)
TQ4P = TritType("TQ4P", 45, 4)

_G_VARIABLE: tuple[TritType, ...] = tuple(
    TritType(f"TQ{K}P_G{g}", 46 + i, K, 256, g)
    for i, (K, g) in enumerate((K, g) for K in (1, 2, 3, 4) for g in (32, 64, 128))
)

_Q4K6: tuple[TritType, ...] = tuple(
    TritType(f"TQ{K}P_Q4K6", 58 + i, K, 256, 32, "q4k6") for i, K in enumerate((1, 2, 3))
)

TQ1PA = TritType("TQ1PA", 61, 1, asym=True)

ALL: tuple[TritType, ...] = (TQ2P, TQ3P, TQ1P, TQ4P) + _G_VARIABLE + _Q4K6 + (TQ1PA,)  
BY_ID: dict[int, TritType] = {t.ggml_id: t for t in ALL}
BY_NAME: dict[str, TritType] = {t.name: t for t in ALL}

BY_KG: dict[tuple[int, int], TritType] = {
    (t.K, t.g): t for t in ALL if t.scale_fmt == "f16" and not t.asym}
BY_KGF: dict[tuple[int, int, str], TritType] = {
    (t.K, t.g, t.scale_fmt): t for t in ALL if not t.asym}
BY_KGA: dict[tuple[int, int], TritType] = {(t.K, t.g): t for t in ALL if t.asym}
