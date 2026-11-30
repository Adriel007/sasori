
from __future__ import annotations

import argparse
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

GGUF_MAGIC = 0x46554747  
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

TQ2P_Q4K6_TYPE = 59
TQ2P_Q4K6_B3_TYPE = 62
QK = 256
SOURCE_BLOCK_BYTES = 148
TARGET_BLOCK_BYTES = 124
PLANE_SOURCE_BYTES = 64
PLANE_TARGET_BYTES = 52

_POW3 = np.asarray([1, 3, 9, 27, 81], dtype=np.uint16)
_POW4 = np.asarray([1, 4, 16, 64], dtype=np.uint16)

_VALUE_SIZES = {
    0: 1,   
    1: 1,   
    2: 2,   
    3: 2,   
    4: 4,   
    5: 4,   
    6: 4,   
    7: 1,   
    10: 8,  
    11: 8,  
    12: 8,  
}
_STRING = 8
_ARRAY = 9
_UINT32 = 4

class GGUFTranscodeError(ValueError):
    pass

@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int  
    type_pos: int  
    offset_pos: int  

    @property
    def elements(self) -> int:
        result = 1
        for dim in self.dims:
            result *= dim
        return result

def _align(value: int, alignment: int) -> int:
    if alignment <= 0 or alignment & (alignment - 1):
        raise GGUFTranscodeError(f"GGUF alignment must be a positive power of two, got {alignment}")
    return (value + alignment - 1) & -alignment

def _read_exact(fh: BinaryIO, size: int) -> bytes:
    data = fh.read(size)
    if len(data) != size:
        raise GGUFTranscodeError(f"truncated GGUF: expected {size} bytes, got {len(data)}")
    return data

def _read_u32(fh: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(fh, 4))[0]

def _read_u64(fh: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(fh, 8))[0]

def _read_string(fh: BinaryIO) -> str:
    size = _read_u64(fh)
    return _read_exact(fh, size).decode("utf-8", errors="strict")

def _skip_value(fh: BinaryIO, value_type: int) -> None:
    if value_type == _STRING:
        fh.seek(_read_u64(fh), os.SEEK_CUR)
        return
    if value_type == _ARRAY:
        element_type = _read_u32(fh)
        count = _read_u64(fh)
        if element_type == _STRING:
            for _ in range(count):
                fh.seek(_read_u64(fh), os.SEEK_CUR)
            return
        element_size = _VALUE_SIZES.get(element_type)
        if element_size is None:
            raise GGUFTranscodeError(f"unsupported GGUF array element type {element_type}")
        fh.seek(count * element_size, os.SEEK_CUR)
        return
    size = _VALUE_SIZES.get(value_type)
    if size is None:
        raise GGUFTranscodeError(f"unsupported GGUF metadata value type {value_type}")
    fh.seek(size, os.SEEK_CUR)

def _parse_header_and_metadata(fh: BinaryIO) -> tuple[int, int, int]:
    magic, version = struct.unpack("<II", _read_exact(fh, 8))
    if magic != GGUF_MAGIC:
        raise GGUFTranscodeError(f"not a GGUF file (magic={magic:#x})")
    if version != GGUF_VERSION:
        raise GGUFTranscodeError(f"GGUF v{version} is unsupported; expected v{GGUF_VERSION}")
    tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))
    alignment = DEFAULT_ALIGNMENT
    for _ in range(kv_count):
        key = _read_string(fh)
        value_type = _read_u32(fh)
        if key == "general.alignment" and value_type == _UINT32:
            alignment = _read_u32(fh)
        else:
            _skip_value(fh, value_type)
    return tensor_count, kv_count, alignment

def _parse_tensor_infos(fh: BinaryIO, tensor_count: int) -> list[TensorInfo]:
    tensors: list[TensorInfo] = []
    for _ in range(tensor_count):
        name = _read_string(fh)
        ndim = _read_u32(fh)
        dims = tuple(_read_u64(fh) for _ in range(ndim))
        type_pos = fh.tell()
        type_id = _read_u32(fh)
        offset_pos = fh.tell()
        offset = _read_u64(fh)
        tensors.append(TensorInfo(name, dims, type_id, offset, type_pos, offset_pos))
    return tensors

def _unpack_strided_2bit(packed: np.ndarray) -> np.ndarray:
    if packed.ndim != 2 or packed.shape[1] != PLANE_SOURCE_BYTES:
        raise ValueError(f"expected B×{PLANE_SOURCE_BYTES} strided planes, got {packed.shape}")
    by_group = packed.reshape(-1, 2, 32)
    shifts = np.asarray([0, 2, 4, 6], dtype=np.uint8)
    digits = (by_group[:, :, None, :] >> shifts[None, None, :, None]) & 0x03
    if np.any(digits > 2):
        raise GGUFTranscodeError("source TQ2P plane contains the unused 2-bit state 3")
    return digits.reshape(-1, QK)

def _pack_base3_plane(digits: np.ndarray) -> np.ndarray:
    if digits.ndim != 2 or digits.shape[1] != QK:
        raise ValueError(f"expected B×{QK} ternary digits, got {digits.shape}")
    if np.any(digits > 2):
        raise GGUFTranscodeError("base-3 encoder received a non-ternary digit")
    front = digits[:, :240].reshape(-1, 48, 5).astype(np.uint16, copy=False)
    base3 = np.sum(front * _POW3[None, None, :], axis=2, dtype=np.uint16).astype(np.uint8)
    tail = digits[:, 240:].reshape(-1, 4, 4).astype(np.uint16, copy=False)
    packed_tail = np.sum(tail * _POW4[None, None, :], axis=2, dtype=np.uint16).astype(np.uint8)
    return np.concatenate((base3, packed_tail), axis=1)

def transcode_block_chunk(source: bytes) -> bytes:
    if len(source) % SOURCE_BLOCK_BYTES:
        raise GGUFTranscodeError(
            f"source chunk has {len(source)} bytes, not a multiple of {SOURCE_BLOCK_BYTES}")
    blocks = np.frombuffer(source, dtype=np.uint8).reshape(-1, SOURCE_BLOCK_BYTES)
    target = np.empty((len(blocks), TARGET_BLOCK_BYTES), dtype=np.uint8)
    for plane in range(2):
        start = plane * PLANE_SOURCE_BYTES
        digits = _unpack_strided_2bit(blocks[:, start:start + PLANE_SOURCE_BYTES])
        encoded = _pack_base3_plane(digits)
        out_start = plane * PLANE_TARGET_BYTES
        target[:, out_start:out_start + PLANE_TARGET_BYTES] = encoded
    
    target[:, 2 * PLANE_TARGET_BYTES:] = blocks[:, 2 * PLANE_SOURCE_BYTES:]
    return target.tobytes()

def _copy_range(source: BinaryIO, target: BinaryIO, offset: int, size: int, chunk_bytes: int) -> None:
    source.seek(offset)
    remaining = size
    while remaining:
        part = _read_exact(source, min(remaining, chunk_bytes))
        target.write(part)
        remaining -= len(part)

def _convert_range(source: BinaryIO, target: BinaryIO, offset: int, block_count: int,
                   chunk_blocks: int) -> None:
    source.seek(offset)
    remaining = block_count
    while remaining:
        current = min(remaining, chunk_blocks)
        raw = _read_exact(source, current * SOURCE_BLOCK_BYTES)
        target.write(transcode_block_chunk(raw))
        remaining -= current

def transcode_gguf(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    chunk_blocks: int = 65_536,
    overwrite: bool = False,
) -> dict[str, int | float | list[str]]:
    source_path = Path(input_path)
    target_path = Path(output_path)
    if source_path.resolve() == target_path.resolve():
        raise GGUFTranscodeError("input and output GGUF paths must differ")
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output: {target_path}")
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")

    source_size = source_path.stat().st_size
    with source_path.open("rb") as source:
        tensor_count, _, alignment = _parse_header_and_metadata(source)
        tensors = _parse_tensor_infos(source, tensor_count)
        data_start = _align(source.tell(), alignment)
        if data_start > source_size:
            raise GGUFTranscodeError("GGUF tensor-data region starts beyond EOF")

    order = sorted(range(len(tensors)), key=lambda index: tensors[index].offset)
    if order and tensors[order[0]].offset != 0:
        raise GGUFTranscodeError("first GGUF tensor offset must be zero")
    segments: dict[int, int] = {}
    for position, index in enumerate(order):
        start = tensors[index].offset
        stop = tensors[order[position + 1]].offset if position + 1 < len(order) else source_size - data_start
        if stop < start:
            raise GGUFTranscodeError("GGUF tensor offsets are not monotonic")
        segments[index] = stop - start

    converted = [index for index, tensor in enumerate(tensors) if tensor.type_id == TQ2P_Q4K6_TYPE]
    if not converted:
        raise GGUFTranscodeError(f"no type-{TQ2P_Q4K6_TYPE} TQ2P-q4k6 tensors found")

    block_counts: dict[int, int] = {}
    for index in converted:
        tensor = tensors[index]
        if tensor.elements % QK:
            raise GGUFTranscodeError(f"{tensor.name}: {tensor.elements} elements is not divisible by {QK}")
        block_count = tensor.elements // QK
        raw_size = block_count * SOURCE_BLOCK_BYTES
        if raw_size > segments[index]:
            raise GGUFTranscodeError(
                f"{tensor.name}: expected {raw_size} source bytes, segment has {segments[index]}")
        block_counts[index] = block_count

    output_offsets: dict[int, int] = {}
    current = 0
    for position, index in enumerate(order):
        output_offsets[index] = current
        if index in block_counts:
            current += block_counts[index] * TARGET_BLOCK_BYTES
            if position + 1 < len(order):
                current = _align(current, alignment)
        else:
            current += segments[index]
    expected_size = data_start + current

    with source_path.open("rb") as source:
        prefix = bytearray(_read_exact(source, data_start))
    for index, tensor in enumerate(tensors):
        if index in block_counts:
            struct.pack_into("<I", prefix, tensor.type_pos, TQ2P_Q4K6_B3_TYPE)
        struct.pack_into("<Q", prefix, tensor.offset_pos, output_offsets[index])

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with source_path.open("rb") as source, target_path.open("wb") as target:
        target.write(prefix)
        for position, index in enumerate(order):
            tensor = tensors[index]
            if target.tell() - data_start != output_offsets[index]:
                raise AssertionError("internal offset accounting error")
            source_offset = data_start + tensor.offset
            if index in block_counts:
                _convert_range(source, target, source_offset, block_counts[index], chunk_blocks)
                if position + 1 < len(order):
                    padding = _align(target.tell() - data_start, alignment) - (target.tell() - data_start)
                    target.write(b"\0" * padding)
            else:
                _copy_range(source, target, source_offset, segments[index], 8 * 1024 * 1024)

    target_size = target_path.stat().st_size
    if target_size != expected_size:
        raise AssertionError(f"wrote {target_size} bytes; ledger predicted {expected_size}")
    raw_before = sum(block_count * SOURCE_BLOCK_BYTES for block_count in block_counts.values())
    raw_after = sum(block_count * TARGET_BLOCK_BYTES for block_count in block_counts.values())
    return {
        "alignment": alignment,
        "data_start": data_start,
        "tensors_total": len(tensors),
        "tensors_transcoded": len(converted),
        "tensor_names": [tensors[index].name for index in converted],
        "superblocks": sum(block_counts.values()),
        "payload_before": raw_before,
        "payload_after": raw_after,
        "payload_delta": raw_before - raw_after,
        "bytes_before": source_size,
        "bytes_after": target_size,
        "physical_delta": source_size - target_size,
        "physical_ratio": (target_size / source_size) if source_size else 1.0,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="source type-59 TQ2P-q4k6 GGUF")
    parser.add_argument("output", help="new type-62 base-3 GGUF")
    parser.add_argument("--chunk-blocks", type=int, default=65_536)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--json", dest="json_path", help="write the exact ledger JSON here")
    args = parser.parse_args()
    stats = transcode_gguf(args.input, args.output, chunk_blocks=args.chunk_blocks, overwrite=args.overwrite)
    rendered = json.dumps(stats, indent=2, sort_keys=True)
    print(rendered)
    if args.json_path:
        Path(args.json_path).write_text(rendered + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
