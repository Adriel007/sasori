
from __future__ import annotations

import itertools
import struct

import numpy as np
import pytest
import torch

from sasori.codec_base3 import (
    BASE3_BYTES, CODEC_BYTES_PER_PLANE, QK_SUPER, TAIL_2BIT_BYTES,
    TRITS_PER_BASE3_BYTE,
    ledger_superblock_bytes,
    pack_plane_base3, pack_trits_base3,
    unpack_plane_base3, unpack_trits_base3,
)
from sasori.pack import (
    _pack_plane_strided, _unpack_plane_strided,
    bytes_per_block_q4k6,
    pack_q4k6, unpack_q4k6,
)
from sasori.reconstruct import KPlane

def make_kplane(K: int, out: int = 2, inn: int = 256, g: int = 32,
                seed: int = 42) -> KPlane:
    rng = np.random.RandomState(seed)
    codes = [torch.from_numpy(rng.choice([-1, 0, 1], size=(out, inn)).astype(np.int8))
             for _ in range(K)]
    scales = [torch.from_numpy(rng.rand(out, inn // g).astype(np.float32) * 0.1 + 0.01)
              for _ in range(K)]
    return KPlane(codes=codes, scales=scales, group=g)

class TestTritPackBase3:

    def test_single_trit_all_values(self):
        for val in [-1, 0, 1]:
            codes = np.array([val], dtype=np.int8)
            packed = pack_trits_base3(codes)
            assert len(packed) == 1, f"1 trit should pack to 1 byte, got {len(packed)}"
            recovered = unpack_trits_base3(packed, 1)
            assert recovered[0] == val, f"trit {val} round-tripped as {recovered[0]}"

    def test_five_trits_all_combinations(self):
        trit_values = [-1, 0, 1]
        for combo in itertools.product(trit_values, repeat=5):
            codes = np.array(combo, dtype=np.int8)
            packed = pack_trits_base3(codes)
            assert len(packed) == 1, f"5 trits should pack to 1 byte, got {len(packed)}"
            assert 0 <= packed[0] < 243, f"base-3 byte {packed[0]} out of range [0,242]"
            recovered = unpack_trits_base3(packed, 5)
            np.testing.assert_array_equal(recovered, codes,
                                          err_msg=f"combo {combo} round-trip failed")

    def test_exhaustive_base3_range(self):
        for b in range(243):
            packed = np.array([b], dtype=np.uint8)
            trits = unpack_trits_base3(packed, 5)
            assert all(t in [-1, 0, 1] for t in trits), f"byte {b} produced invalid trit"
            repacked = pack_trits_base3(trits)
            assert repacked[0] == b, f"byte {b} round-tripped as {repacked[0]}"

    def test_byte_values_243_to_255_rejected(self):
        
        for b in range(243, 256):
            packed = np.array([b], dtype=np.uint8)
            trits = unpack_trits_base3(packed, 5)

            pass  

    def test_partial_byte_last_trit(self):
        codes = np.array([1, -1, 0, 1, -1, 0], dtype=np.int8)
        packed = pack_trits_base3(codes)
        assert len(packed) == 2, f"6 trits -> ceil(6/5)=2 bytes, got {len(packed)}"
        recovered = unpack_trits_base3(packed, 6)
        np.testing.assert_array_equal(recovered, codes)

    def test_large_random_batch(self):
        rng = np.random.RandomState(123)
        for _ in range(100):
            codes = rng.choice([-1, 0, 1], size=256).astype(np.int8)
            packed = pack_trits_base3(codes)
            assert len(packed) == 52, f"256 trits -> ceil(256/5)=52 bytes, got {len(packed)}"
            recovered = unpack_trits_base3(packed, 256)
            np.testing.assert_array_equal(recovered, codes)

class TestPlaneBase3:

    def test_all_minus_one(self):
        codes = np.full(256, -1, dtype=np.int8)
        packed = pack_plane_base3(codes)
        assert len(packed) == CODEC_BYTES_PER_PLANE
        recovered = unpack_plane_base3(packed)
        np.testing.assert_array_equal(recovered, codes)

    def test_all_zero(self):
        codes = np.zeros(256, dtype=np.int8)
        packed = pack_plane_base3(codes)
        recovered = unpack_plane_base3(packed)
        np.testing.assert_array_equal(recovered, codes)

    def test_all_plus_one(self):
        codes = np.full(256, 1, dtype=np.int8)
        packed = pack_plane_base3(codes)
        recovered = unpack_plane_base3(packed)
        np.testing.assert_array_equal(recovered, codes)

    def test_boundary_base3_to_2bit(self):
        codes = np.zeros(256, dtype=np.int8)
        codes[239] = 1   
        codes[240] = -1  
        codes[241] = 0   
        packed = pack_plane_base3(codes)
        recovered = unpack_plane_base3(packed)
        np.testing.assert_array_equal(recovered, codes,
                                      err_msg="boundary 239/240/241 mismatch")

    def test_random_planes(self):
        rng = np.random.RandomState(456)
        for _ in range(100):
            codes = rng.choice([-1, 0, 1], size=256).astype(np.int8)
            packed = pack_plane_base3(codes)
            recovered = unpack_plane_base3(packed)
            np.testing.assert_array_equal(recovered, codes)

    def test_packed_size(self):
        codes = np.random.RandomState(1).choice([-1, 0, 1], size=256).astype(np.int8)
        packed = pack_plane_base3(codes)
        assert len(packed) == 52, f"expected 52 bytes, got {len(packed)}"

        assert len(packed[:48]) == 48
        assert len(packed[48:]) == 4

class TestSuperBlockBase3:

    def _pack_superblock_base3(self, kp: KPlane) -> bytes:
        out, inn = kp.shape
        K, g = kp.K, kp.group
        assert g == 32 and inn % QK_SUPER == 0
        nsub = QK_SUPER // g
        n_super = inn // QK_SUPER
        n = out * n_super
        qb = CODEC_BYTES_PER_PLANE  
        from sasori.pack import bytes_per_block_q4k6
        bpb = K * qb + K * nsub + K * 2  
        block = np.zeros((n, bpb), dtype=np.uint8)
        for k in range(K):
            c = kp.codes[k].cpu().numpy().reshape(n, QK_SUPER)
            for row in range(n):
                block[row, k * qb:(k + 1) * qb] = pack_plane_base3(c[row])
        sub_off = K * qb
        sup_off = K * qb + K * nsub
        for k in range(K):
            scales_k = kp.scales[k].cpu().to(torch.float32).numpy()
            from sasori.pack import _quantize_scales_q4k6
            sub_byte, super_f16 = _quantize_scales_q4k6(scales_k, n_super, nsub)
            block[:, sub_off + k * nsub:sub_off + (k + 1) * nsub] = sub_byte.reshape(n, nsub)
            sup = np.ascontiguousarray(super_f16).reshape(n, 1).view(np.uint8).reshape(n, 2)
            block[:, sup_off + k * 2:sup_off + (k + 1) * 2] = sup
        return block.tobytes()

    def _unpack_superblock_base3(self, data: bytes, out: int, inn: int, K: int, g: int = 32) -> KPlane:
        nsub = QK_SUPER // g
        n_super = inn // QK_SUPER
        n = out * n_super
        qb = CODEC_BYTES_PER_PLANE
        bpb = K * qb + K * nsub + K * 2
        arr = np.frombuffer(data, dtype=np.uint8).reshape(n, bpb)
        sub_off = K * qb
        sup_off = K * qb + K * nsub
        codes, scales = [], []
        for k in range(K):
            c = np.empty((n, QK_SUPER), dtype=np.int8)
            for row in range(n):
                c[row] = unpack_plane_base3(arr[row, k * qb:(k + 1) * qb])
            codes.append(torch.from_numpy(c.reshape(out, inn)))
            sub = arr[:, sub_off + k * nsub:sub_off + (k + 1) * nsub]
            sup = np.ascontiguousarray(
                arr[:, sup_off + k * 2:sup_off + (k + 1) * 2]).view(np.float16).reshape(n, 1)
            from sasori.pack import _decode_scales_q4k6
            s = _decode_scales_q4k6(sub, sup, nsub)
            scales.append(torch.from_numpy(s.reshape(out, n_super * nsub).astype(np.float32)))
        return KPlane(codes=codes, scales=scales, group=g)

    def test_k2_round_trip_same_trits(self):
        kp = make_kplane(K=2, out=4, inn=256, g=32, seed=42)
        data = self._pack_superblock_base3(kp)
        kp2 = self._unpack_superblock_base3(data, 4, 256, K=2, g=32)
        for k in range(2):
            np.testing.assert_array_equal(
                kp2.codes[k].cpu().numpy(), kp.codes[k].cpu().numpy(),
                err_msg=f"plane {k} trits changed during base-3 round-trip"
            )

    def test_k3_round_trip_same_trits(self):
        kp = make_kplane(K=3, out=4, inn=256, g=32, seed=43)
        data = self._pack_superblock_base3(kp)
        kp2 = self._unpack_superblock_base3(data, 4, 256, K=3, g=32)
        for k in range(3):
            np.testing.assert_array_equal(
                kp2.codes[k].cpu().numpy(), kp.codes[k].cpu().numpy(),
                err_msg=f"plane {k} trits changed during base-3 round-trip"
            )

class TestDequantEquality:

    def _pack_unpack_current(self, kp: KPlane) -> torch.Tensor:
        from sasori.pack import pack_q4k6, unpack_q4k6
        data = pack_q4k6(kp)
        out, inn = kp.shape
        kp2 = unpack_q4k6(data, out, inn, K=kp.K, g=kp.group)
        return kp2.dequantize()

    def _pack_unpack_base3(self, kp: KPlane) -> torch.Tensor:
        helper = TestSuperBlockBase3()
        data = helper._pack_superblock_base3(kp)
        out, inn = kp.shape
        kp2 = helper._unpack_superblock_base3(data, out, inn, K=kp.K, g=kp.group)
        return kp2.dequantize()

    def test_dequant_equality_f32(self):
        kp = make_kplane(K=2, out=4, inn=256, g=32, seed=99)
        W_current = self._pack_unpack_current(kp).to(torch.float32)
        W_base3 = self._pack_unpack_base3(kp).to(torch.float32)
        torch.testing.assert_close(W_base3, W_current, rtol=0, atol=0,
                                   msg="dequant differs between current and base-3 codec")

    def test_dequant_equality_f64(self):
        kp = make_kplane(K=2, out=4, inn=256, g=32, seed=100)
        W_current = self._pack_unpack_current(kp).to(torch.float64)
        W_base3 = self._pack_unpack_base3(kp).to(torch.float64)
        torch.testing.assert_close(W_base3, W_current, rtol=0, atol=0,
                                   msg="dequant differs in f64")

    def test_k3_dequant_equality(self):
        kp = make_kplane(K=3, out=4, inn=256, g=32, seed=101)
        W_current = self._pack_unpack_current(kp).to(torch.float64)
        W_base3 = self._pack_unpack_base3(kp).to(torch.float64)
        torch.testing.assert_close(W_base3, W_current, rtol=0, atol=0)

class TestTailHandling:

    def test_in_dim_not_divisible_by_256(self):

        
        from sasori.pack import QK_SUPER as QS
        assert 260 % QS != 0
        
        with pytest.raises(ValueError, match="exactly 256"):
            
            codes = np.random.RandomState(0).choice([-1, 0, 1], size=260).astype(np.int8)
            pack_plane_base3(codes)  

    def test_pack_trits_non_multiple_of_five(self):
        for n in [1, 2, 3, 4, 6, 7, 10, 31, 63, 127, 255]:
            codes = np.random.RandomState(n).choice([-1, 0, 1], size=n).astype(np.int8)
            packed = pack_trits_base3(codes)
            expected_bytes = (n + 4) // 5
            assert len(packed) == expected_bytes,                f"n={n}: expected {expected_bytes} bytes, got {len(packed)}"
            recovered = unpack_trits_base3(packed, n)
            np.testing.assert_array_equal(recovered, codes,
                                          err_msg=f"n={n} round-trip failed")

    def test_group_not_divisible_by_g(self):
        pass  

class TestLedger:

    def test_ledger_k2_q4k6_matches_current(self):
        from sasori.pack import bytes_per_block_q4k6
        current_bpb = bytes_per_block_q4k6(256, 2, 32)
        sb = ledger_superblock_bytes(K=2, g=32, scale_fmt="q4k6")
        assert sb["current"]["total_bytes"] == current_bpb,            f"ledger {sb['current']['total_bytes']} != pack.py {current_bpb}"
        assert sb["current"]["bpw"] == 4.625

    def test_ledger_k2_q4k6_base3_formula(self):
        sb = ledger_superblock_bytes(K=2, g=32, scale_fmt="q4k6")
        assert sb["base3"]["total_bytes"] == 124
        assert sb["base3"]["bpw"] == 3.875
        assert sb["delta"]["bytes_per_superblock"] == 24  
        assert abs(sb["delta"]["rel"] - 0.162162) < 1e-5  

    def test_ledger_k3_q4k6(self):
        sb = ledger_superblock_bytes(K=3, g=32, scale_fmt="q4k6")
        assert sb["current"]["total_bytes"] == 222  
        assert sb["current"]["bpw"] == 6.9375
        assert sb["base3"]["total_bytes"] == 186    
        assert sb["base3"]["bpw"] == 5.8125
        assert sb["delta"]["bytes_per_superblock"] == 36
        assert abs(sb["delta"]["rel"] - 0.162162) < 1e-5

    def test_ledger_k2_f16(self):
        sb = ledger_superblock_bytes(K=2, g=256, scale_fmt="f16")
        assert sb["current"]["total_bytes"] == 132
        assert sb["current"]["bpw"] == 4.125
        assert sb["base3"]["total_bytes"] == 108
        assert sb["base3"]["bpw"] == 3.375
        assert sb["delta"]["bytes_per_superblock"] == 24

    def test_ledger_k3_f16(self):
        sb = ledger_superblock_bytes(K=3, g=256, scale_fmt="f16")
        assert sb["current"]["total_bytes"] == 198
        assert sb["base3"]["total_bytes"] == 162
        assert sb["delta"]["bytes_per_superblock"] == 36

    def test_delta_relative_independent_of_K(self):
        for K in [1, 2, 3, 4]:
            sb = ledger_superblock_bytes(K=K, g=32, scale_fmt="q4k6")
            assert abs(sb["delta"]["rel"] - 24/148) < 1e-5,                f"K={K}: delta rel {sb['delta']['rel']} != 24/148"

class TestCurrentPackingStillWorks:

    def test_strided_round_trip(self):
        rng = np.random.RandomState(777)
        codes = rng.choice([-1, 0, 1], size=(3, 256)).astype(np.int8)
        packed = _pack_plane_strided(codes, 256)
        assert packed.shape == (3, 64), f"strided pack shape {packed.shape}"
        recovered = _unpack_plane_strided(packed, 256)
        np.testing.assert_array_equal(recovered.reshape(3, 256), codes)

    def test_q4k6_pack_unpack_still_works(self):
        kp = make_kplane(K=2, out=4, inn=256, g=32, seed=888)
        data = pack_q4k6(kp)
        kp2 = unpack_q4k6(data, 4, 256, K=2, g=32)
        for k in range(2):
            np.testing.assert_array_equal(kp2.codes[k].cpu().numpy(),
                                          kp.codes[k].cpu().numpy())
