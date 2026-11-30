
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from sasori.codec3_transcode import (
    GGUF_MAGIC,
    PLANE_SOURCE_BYTES,
    SOURCE_BLOCK_BYTES,
    TARGET_BLOCK_BYTES,
    TQ2P_Q4K6_B3_TYPE,
    TQ2P_Q4K6_TYPE,
    _unpack_strided_2bit,
    transcode_block_chunk,
    transcode_gguf,
)
from sasori.codec_base3 import unpack_plane_base3
from sasori.pack import _pack_plane_strided

def _pack_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw

def _align(value: int, alignment: int = 32) -> int:
    return (value + alignment - 1) & -alignment

def _source_block(seed: int = 7) -> tuple[bytes, np.ndarray, np.ndarray, bytes]:
    rng = np.random.default_rng(seed)
    codes1 = rng.integers(-1, 2, 256, dtype=np.int8)
    codes2 = rng.integers(-1, 2, 256, dtype=np.int8)
    planes = np.concatenate((
        _pack_plane_strided(codes1.reshape(1, -1), 256),
        _pack_plane_strided(codes2.reshape(1, -1), 256),
    ), axis=1).reshape(-1)

    scales = np.arange(20, dtype=np.uint8) + 17
    return bytes(np.concatenate((planes, scales))), codes1, codes2, bytes(scales)

def _write_minimal_gguf(path: Path, block: bytes) -> bytes:
    assert len(block) == SOURCE_BLOCK_BYTES
    untouched = b"abcdefghijkl"  
    header = struct.pack("<IIQQ", GGUF_MAGIC, 3, 2, 1)
    
    metadata = _pack_string("general.alignment") + struct.pack("<II", 4, 32)
    info_a = _pack_string("weight") + struct.pack("<IQIQ", 1, 256, TQ2P_Q4K6_TYPE, 0)
    info_b = _pack_string("untouched") + struct.pack("<IQIQ", 1, 3, 0, _align(len(block)))
    data_start = _align(len(header) + len(metadata) + len(info_a) + len(info_b))
    payload = block + b"\0" * (_align(len(block)) - len(block)) + untouched
    path.write_bytes(header + metadata + info_a + info_b + b"\0" * (data_start - len(header) - len(metadata) - len(info_a) - len(info_b)) + payload)
    return untouched

def _read_tensor_infos(data: bytes) -> tuple[int, list[tuple[str, int, int]]]:
    tensor_count = struct.unpack_from("<Q", data, 8)[0]
    kv_count = struct.unpack_from("<Q", data, 16)[0]
    cursor = 24
    for _ in range(kv_count):
        length = struct.unpack_from("<Q", data, cursor)[0]
        cursor += 8 + length
        value_type = struct.unpack_from("<I", data, cursor)[0]
        cursor += 4
        assert value_type == 4
        cursor += 4
    infos = []
    for _ in range(tensor_count):
        length = struct.unpack_from("<Q", data, cursor)[0]
        cursor += 8
        name = data[cursor:cursor + length].decode()
        cursor += length
        ndim = struct.unpack_from("<I", data, cursor)[0]
        cursor += 4 + ndim * 8
        type_id = struct.unpack_from("<I", data, cursor)[0]
        cursor += 4
        offset = struct.unpack_from("<Q", data, cursor)[0]
        cursor += 8
        infos.append((name, type_id, offset))
    return _align(cursor), infos

def test_transcode_block_chunk_preserves_symbols_and_scale_bytes():
    source, codes1, codes2, scales = _source_block()
    target = transcode_block_chunk(source)
    assert len(target) == TARGET_BLOCK_BYTES
    np.testing.assert_array_equal(unpack_plane_base3(np.frombuffer(target[:52], dtype=np.uint8)), codes1)
    np.testing.assert_array_equal(unpack_plane_base3(np.frombuffer(target[52:104], dtype=np.uint8)), codes2)
    assert target[104:] == scales

    np.testing.assert_array_equal(
        _unpack_strided_2bit(
            np.frombuffer(source[:PLANE_SOURCE_BYTES], dtype=np.uint8).reshape(1, -1)
        )[0].astype(np.int16).astype(np.int8) - 1,
        codes1,
    )

def test_transcode_gguf_rewrites_relative_offsets_and_exact_ledger(tmp_path: Path):
    source, codes1, codes2, _ = _source_block(13)
    original = tmp_path / "source.gguf"
    output = tmp_path / "base3.gguf"
    untouched = _write_minimal_gguf(original, source)

    stats = transcode_gguf(original, output, chunk_blocks=1)
    assert stats["tensors_transcoded"] == 1
    assert stats["superblocks"] == 1
    assert stats["payload_delta"] == SOURCE_BLOCK_BYTES - TARGET_BLOCK_BYTES == 24
    assert stats["bytes_after"] == output.stat().st_size
    assert stats["physical_delta"] == original.stat().st_size - output.stat().st_size

    data = output.read_bytes()
    data_start, infos = _read_tensor_infos(data)
    assert infos == [("weight", TQ2P_Q4K6_B3_TYPE, 0), ("untouched", 0, _align(TARGET_BLOCK_BYTES))]
    block = data[data_start:data_start + TARGET_BLOCK_BYTES]
    np.testing.assert_array_equal(unpack_plane_base3(np.frombuffer(block[:52], dtype=np.uint8)), codes1)
    np.testing.assert_array_equal(unpack_plane_base3(np.frombuffer(block[52:104], dtype=np.uint8)), codes2)
    assert data[data_start + _align(TARGET_BLOCK_BYTES):data_start + _align(TARGET_BLOCK_BYTES) + len(untouched)] == untouched
