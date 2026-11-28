"""Sponge Schematic v2 & v3 (.schem) binary NBT + gzip exporter and reader."""

from __future__ import annotations

import gzip
import io
import struct
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .blocks_26_3 import BlockState
from .config import settings


class SchematicExportError(ValueError):
    """Raised when schematic inputs or NBT encoding/decoding fail validation."""


# NBT Tag IDs
TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12


def encode_varint(value: int) -> bytes:
    """Encode a non-negative 32-bit integer as Sponge Schematic VarInt (7-bit chunks, MSB cont)."""
    if value < 0 or value > 0x7FFFFFFF:
        raise SchematicExportError(f"VarInt value out of unsigned 31-bit range: {value}")
    out = bytearray()
    v = int(value)
    while True:
        byte = v & 0x7F
        v >>= 7
        if v != 0:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def encode_varint_array(indices: Sequence[int] | np.ndarray) -> bytes:
    """Encode an integer sequence/1D array as concatenated VarInt bytes."""
    buf = bytearray()
    for val in indices:
        v = int(val)
        if v < 0 or v > 0x7FFFFFFF:
            raise SchematicExportError(f"VarInt value out of range: {v}")
        while True:
            b = v & 0x7F
            v >>= 7
            if v != 0:
                buf.append(b | 0x80)
            else:
                buf.append(b)
                break
    return bytes(buf)


def decode_varint_array(data: bytes | bytearray, expected_len: int | None = None) -> list[int]:
    """Decode concatenated VarInt bytes back into integer list."""
    out: list[int] = []
    i = 0
    n = len(data)
    while i < n:
        value = 0
        shift = 0
        while True:
            if i >= n:
                raise SchematicExportError("Truncated VarInt stream.")
            b = data[i]
            i += 1
            value |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
            if shift > 35:
                raise SchematicExportError("VarInt exceeds maximum 5 bytes.")
        out.append(value)
    if expected_len is not None and len(out) != expected_len:
        raise SchematicExportError(
            f"Decoded VarInt count {len(out)} does not match expected {expected_len}."
        )
    return out


# ---- Minimal pure-Python Binary NBT writer/reader ----

class _NBTShortU:
    """Wrapper to write an unsigned 16-bit integer (0..65535) into a 2-byte NBT Short slot."""

    def __init__(self, value: int) -> None:
        self.value = value


class _NBTByteArray:
    def __init__(self, data: bytes) -> None:
        self.data = data


class _NBTIntArray:
    def __init__(self, values: Sequence[int]) -> None:
        self.values = [int(v) for v in values]


class _NBTLong(int):
    pass


class _NBTList:
    def __init__(self, elem_type: int, items: list[Any]) -> None:
        self.elem_type = elem_type
        self.items = items


def _write_string(buf: io.BytesIO, text: str) -> None:
    raw = text.encode("utf-8")
    buf.write(struct.pack(">H", len(raw)))
    buf.write(raw)


def _tag_type(value: Any) -> int:
    if isinstance(value, _NBTShortU):
        return TAG_SHORT
    if isinstance(value, _NBTByteArray):
        return TAG_BYTE_ARRAY
    if isinstance(value, _NBTIntArray):
        return TAG_INT_ARRAY
    if isinstance(value, _NBTLong):
        return TAG_LONG
    if isinstance(value, _NBTList):
        return TAG_LIST
    if isinstance(value, bool):
        return TAG_BYTE
    if isinstance(value, int):
        return TAG_INT
    if isinstance(value, str):
        return TAG_STRING
    if isinstance(value, dict):
        return TAG_COMPOUND
    raise SchematicExportError(f"Unsupported NBT value type: {type(value).__name__}")


def _write_payload(buf: io.BytesIO, value: Any) -> None:
    if isinstance(value, _NBTShortU):
        buf.write(struct.pack(">H", value.value))
    elif isinstance(value, _NBTByteArray):
        buf.write(struct.pack(">i", len(value.data)))
        buf.write(value.data)
    elif isinstance(value, _NBTIntArray):
        buf.write(struct.pack(">i", len(value.values)))
        for item in value.values:
            buf.write(struct.pack(">i", item))
    elif isinstance(value, _NBTLong):
        buf.write(struct.pack(">q", int(value)))
    elif isinstance(value, _NBTList):
        buf.write(struct.pack(">bi", value.elem_type, len(value.items)))
        for item in value.items:
            _write_payload(buf, item)
    elif isinstance(value, bool):
        buf.write(struct.pack(">b", 1 if value else 0))
    elif isinstance(value, int):
        buf.write(struct.pack(">i", value))
    elif isinstance(value, str):
        _write_string(buf, value)
    elif isinstance(value, dict):
        for k, v in value.items():
            t = _tag_type(v)
            buf.write(struct.pack(">b", t))
            _write_string(buf, str(k))
            _write_payload(buf, v)
        buf.write(struct.pack(">b", TAG_END))
    else:
        raise SchematicExportError(f"Cannot serialize NBT value: {value!r}")


def _dumps_nbt(root_name: str, root_compound: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    buf.write(struct.pack(">b", TAG_COMPOUND))
    _write_string(buf, root_name)
    _write_payload(buf, root_compound)
    return gzip.compress(buf.getvalue())


def _read_exact(stream: io.BytesIO, n: int) -> bytes:
    chunk = stream.read(n)
    if len(chunk) != n:
        raise SchematicExportError("Unexpected EOF while parsing NBT stream.")
    return chunk


def _read_string(stream: io.BytesIO) -> str:
    (length,) = struct.unpack(">H", _read_exact(stream, 2))
    return _read_exact(stream, length).decode("utf-8")


def _read_payload(stream: io.BytesIO, tag_id: int) -> Any:
    if tag_id == TAG_BYTE:
        return struct.unpack(">b", _read_exact(stream, 1))[0]
    if tag_id == TAG_SHORT:
        return struct.unpack(">H", _read_exact(stream, 2))[0]
    if tag_id == TAG_INT:
        return struct.unpack(">i", _read_exact(stream, 4))[0]
    if tag_id == TAG_LONG:
        return struct.unpack(">q", _read_exact(stream, 8))[0]
    if tag_id == TAG_FLOAT:
        return struct.unpack(">f", _read_exact(stream, 4))[0]
    if tag_id == TAG_DOUBLE:
        return struct.unpack(">d", _read_exact(stream, 8))[0]
    if tag_id == TAG_BYTE_ARRAY:
        (length,) = struct.unpack(">i", _read_exact(stream, 4))
        return _read_exact(stream, length)
    if tag_id == TAG_STRING:
        return _read_string(stream)
    if tag_id == TAG_LIST:
        elem_type, length = struct.unpack(">bi", _read_exact(stream, 5))
        return [_read_payload(stream, elem_type) for _ in range(length)]
    if tag_id == TAG_COMPOUND:
        result: dict[str, Any] = {}
        while True:
            (sub_tag,) = struct.unpack(">b", _read_exact(stream, 1))
            if sub_tag == TAG_END:
                break
            name = _read_string(stream)
            result[name] = _read_payload(stream, sub_tag)
        return result
    if tag_id == TAG_INT_ARRAY:
        (length,) = struct.unpack(">i", _read_exact(stream, 4))
        return [struct.unpack(">i", _read_exact(stream, 4))[0] for _ in range(length)]
    if tag_id == TAG_LONG_ARRAY:
        (length,) = struct.unpack(">i", _read_exact(stream, 4))
        return [struct.unpack(">q", _read_exact(stream, 8))[0] for _ in range(length)]
    raise SchematicExportError(f"Unknown NBT tag ID: {tag_id}")


def _loads_nbt(raw_gzip: bytes) -> tuple[str, dict[str, Any]]:
    raw = gzip.decompress(raw_gzip)
    stream = io.BytesIO(raw)
    (tag_id,) = struct.unpack(">b", _read_exact(stream, 1))
    if tag_id != TAG_COMPOUND:
        raise SchematicExportError(f"Root NBT tag must be Compound (10), got {tag_id}")
    root_name = _read_string(stream)
    payload = _read_payload(stream, TAG_COMPOUND)
    return root_name, payload


# ---- Validation & Preparation ----

def _prepare_palette_and_flat_indices(
    grid: np.ndarray,
    block_states: Sequence[BlockState | str] | Mapping[int, BlockState | str],
) -> tuple[tuple[int, int, int], dict[str, int], np.ndarray]:
    if not isinstance(grid, np.ndarray) or grid.ndim != 3:
        raise SchematicExportError("grid must be a 3D NumPy array with shape (Width, Height, Length).")
    width, height, length = (int(d) for d in grid.shape)
    if width <= 0 or height <= 0 or length <= 0:
        raise SchematicExportError(f"Grid dimensions must be positive; got {(width, height, length)}.")
    if width > 65535 or height > 65535 or length > 65535:
        raise SchematicExportError(f"Grid dimensions exceed 65535 limit: {(width, height, length)}.")
    total_blocks = width * height * length
    if total_blocks > settings.max_blocks:
        raise SchematicExportError(
            f"Total blocks ({total_blocks}) exceeds MAX_BLOCKS ({settings.max_blocks})."
        )

    idx_to_str: dict[int, str] = {}
    if isinstance(block_states, Mapping):
        for k, v in block_states.items():
            idx_to_str[int(k)] = v.to_string() if isinstance(v, BlockState) else BlockState.parse(str(v)).to_string()
    else:
        for i, v in enumerate(block_states):
            idx_to_str[i] = v.to_string() if isinstance(v, BlockState) else BlockState.parse(str(v)).to_string()

    if not idx_to_str:
        raise SchematicExportError("block_states palette cannot be empty.")

    # Verify every grid value is present in block_states
    unique_indices = np.unique(grid)
    for u in unique_indices:
        ui = int(u)
        if ui not in idx_to_str:
            raise SchematicExportError(f"Grid references palette index {ui} missing from block_states.")

    # Canonical Sponge Palette: minecraft:air is ALWAYS index 0
    palette: dict[str, int] = {"minecraft:air": 0}
    remap: dict[int, int] = {}
    next_idx = 1
    for old_idx in sorted(idx_to_str.keys()):
        b_str = idx_to_str[old_idx]
        if b_str == "minecraft:air":
            remap[old_idx] = 0
        else:
            if b_str not in palette:
                palette[b_str] = next_idx
                next_idx += 1
            remap[old_idx] = palette[b_str]

    # Sponge order: index = x + z * Width + y * Width * Length
    # grid has shape (W, H, L) indexed as grid[x, y, z] -> transpose to (y, z, x) and ravel!
    ordered = np.transpose(grid, (1, 2, 0)).ravel()
    if all(remap[int(u)] == int(u) for u in unique_indices):
        flat_indices = ordered.astype(np.int64, copy=False)
    else:
        lut_size = max(int(unique_indices.max()), max(remap.keys())) + 1
        lut = np.zeros(lut_size, dtype=np.int64)
        for k, v in remap.items():
            lut[k] = v
        flat_indices = lut[ordered.astype(np.int64)]

    return (width, height, length), palette, flat_indices


def _build_metadata(offset: tuple[int, int, int], metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    meta_in = dict(metadata or {})
    return {
        "WEOffsetX": int(meta_in.get("WEOffsetX", offset[0])),
        "WEOffsetY": int(meta_in.get("WEOffsetY", offset[1])),
        "WEOffsetZ": int(meta_in.get("WEOffsetZ", offset[2])),
        "Name": str(meta_in.get("Name", "SchemArchitectBuild")),
        "Author": str(meta_in.get("Author", "Rotex")),
        "Date": _NBTLong(int(meta_in.get("Date", int(time.time() * 1000)))),
    }


def export_schem_v2(
    grid: np.ndarray,
    block_states: Sequence[BlockState | str] | Mapping[int, BlockState | str],
    offset: tuple[int, int, int] = (0, 0, 0),
    metadata: Mapping[str, Any] | None = None,
) -> bytes:
    """Export 3D block index grid to gzipped Sponge Schematic v2 (.schem)."""
    (width, height, length), palette, flat_indices = _prepare_palette_and_flat_indices(grid, block_states)
    block_data = encode_varint_array(flat_indices)
    root: dict[str, Any] = {
        "Version": 2,
        "DataVersion": int(settings.mc_data_version),
        "Width": _NBTShortU(width),
        "Height": _NBTShortU(height),
        "Length": _NBTShortU(length),
        "PaletteMax": len(palette),
        "Palette": palette,
        "BlockData": _NBTByteArray(block_data),
        "Offset": _NBTIntArray(offset),
        "Metadata": _build_metadata(offset, metadata),
    }
    return _dumps_nbt("", root)


def export_schem_v3(
    grid: np.ndarray,
    block_states: Sequence[BlockState | str] | Mapping[int, BlockState | str],
    offset: tuple[int, int, int] = (0, 0, 0),
    metadata: Mapping[str, Any] | None = None,
) -> bytes:
    """Export 3D block index grid to gzipped Sponge Schematic v3 (.schem)."""
    (width, height, length), palette, flat_indices = _prepare_palette_and_flat_indices(grid, block_states)
    block_data = encode_varint_array(flat_indices)
    schematic_body: dict[str, Any] = {
        "Version": 3,
        "DataVersion": int(settings.mc_data_version),
        "Width": _NBTShortU(width),
        "Height": _NBTShortU(height),
        "Length": _NBTShortU(length),
        "Offset": _NBTIntArray(offset),
        "Metadata": _build_metadata(offset, metadata),
        "Blocks": {
            "Palette": palette,
            "Data": _NBTByteArray(block_data),
            "BlockEntities": _NBTList(TAG_COMPOUND, []),
        },
    }
    return _dumps_nbt("", {"Schematic": schematic_body})


def read_schem(source: str | Path | bytes) -> dict[str, Any]:
    """Read a Sponge Schematic v2 or v3 (.schem) file or bytes and reconstruct the 3D grid."""
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    else:
        raw_bytes = bytes(source)

    _root_name, root = _loads_nbt(raw_bytes)
    if "Schematic" in root and isinstance(root["Schematic"], dict):
        body = root["Schematic"]
    else:
        body = root

    version = int(body["Version"])
    data_version = int(body["DataVersion"])
    width = int(body["Width"]) & 0xFFFF
    height = int(body["Height"]) & 0xFFFF
    length = int(body["Length"]) & 0xFFFF
    offset = tuple(int(v) for v in body.get("Offset", [0, 0, 0]))
    metadata = dict(body.get("Metadata", {}))

    if version == 2:
        palette = {str(k): int(v) for k, v in body["Palette"].items()}
        raw_data = body["BlockData"]
    elif version == 3:
        blocks_compound = body["Blocks"]
        palette = {str(k): int(v) for k, v in blocks_compound["Palette"].items()}
        raw_data = blocks_compound["Data"]
    else:
        raise SchematicExportError(f"Unsupported schematic version: {version}")

    expected = width * height * length
    flat_indices = decode_varint_array(raw_data, expected_len=expected)
    arr_yzx = np.array(flat_indices, dtype=np.int32).reshape((height, length, width))
    grid = np.transpose(arr_yzx, (2, 0, 1)).copy()  # back to (Width, Height, Length)

    inv_palette = {idx: name for name, idx in palette.items()}
    return {
        "version": version,
        "data_version": data_version,
        "width": width,
        "height": height,
        "length": length,
        "offset": offset,
        "metadata": metadata,
        "palette": palette,
        "inv_palette": inv_palette,
        "grid": grid,
    }
