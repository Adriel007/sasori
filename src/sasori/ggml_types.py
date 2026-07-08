from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class TritType:

    name: str
    ggml_id: int
    K: int
    qk: int = 256

    def block_bytes(self) -> int:
        return self.K * (self.qk // 4) + self.K * 2

    @property
    def bpw(self) -> float:
        return self.block_bytes() * 8 / self.qk

TQ2P = TritType("TQ2P", 42, 2)
TQ3P = TritType("TQ3P", 43, 3)

ALL: tuple[TritType, ...] = (TQ2P, TQ3P)
BY_K: dict[int, TritType] = {t.K: t for t in ALL}
BY_ID: dict[int, TritType] = {t.ggml_id: t for t in ALL}
BY_NAME: dict[str, TritType] = {t.name: t for t in ALL}
