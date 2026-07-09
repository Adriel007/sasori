from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class TritType:

    name: str
    ggml_id: int
    K: int
    qk: int = 256
    g: int = 256

    @property
    def nsub(self) -> int:
        return self.qk // self.g

    def block_bytes(self) -> int:
        return self.K * (self.qk // 4) + self.K * self.nsub * 2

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

ALL: tuple[TritType, ...] = (TQ2P, TQ3P, TQ1P, TQ4P) + _G_VARIABLE  
BY_ID: dict[int, TritType] = {t.ggml_id: t for t in ALL}
BY_NAME: dict[str, TritType] = {t.name: t for t in ALL}
BY_KG: dict[tuple[int, int], TritType] = {(t.K, t.g): t for t in ALL}
