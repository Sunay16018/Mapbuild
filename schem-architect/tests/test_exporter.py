"""Tests for Sponge Schematic v2 & v3 VarInt encoding and round-trip NBT I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.blocks_26_3 import BlockState
from backend.schematics_exporter import (
    SchematicExportError,
    decode_varint_array,
    encode_varint,
    encode_varint_array,
    export_schem_v2,
    export_schem_v3,
    read_schem,
)


def test_varint_boundary_values() -> None:
    values = [0, 1, 127, 128, 16383, 16384, 2**21 - 1, 2**21]
    for v in values:
        enc = encode_varint(v)
        dec = decode_varint_array(enc, expected_len=1)
        assert dec == [v]
    arr_enc = encode_varint_array(values)
    assert decode_varint_array(arr_enc, expected_len=len(values)) == values

    with pytest.raises(SchematicExportError):
        encode_varint(-1)


def test_schem_v2_and_v3_round_trip(tmp_path: Path) -> None:
    # Intentionally pass air at index 2 to verify exporter forces air -> index 0
    palette_in = [
        BlockState("minecraft:poplar_planks"),
        BlockState.parse("minecraft:poplar_log[axis=y]"),
        BlockState("minecraft:air"),
        BlockState.parse("minecraft:lantern[hanging=true]"),
    ]
    grid = np.full((3, 4, 5), 2, dtype=np.int32)
    grid[0, 0, 0] = 0
    grid[1, 2, 3] = 1
    grid[2, 3, 4] = 3

    raw_v2 = export_schem_v2(
        grid,
        palette_in,
        offset=(-1, 0, -2),
        metadata={"Name": "TestManor"},
    )
    out_v2_path = tmp_path / "test_v2.schem"
    out_v2_path.write_bytes(raw_v2)

    parsed_v2 = read_schem(out_v2_path)
    assert parsed_v2["version"] == 2
    assert (parsed_v2["width"], parsed_v2["height"], parsed_v2["length"]) == (3, 4, 5)
    assert parsed_v2["palette"]["minecraft:air"] == 0
    assert parsed_v2["offset"] == (-1, 0, -2)
    assert parsed_v2["metadata"]["Author"] == "Rotex"
    assert parsed_v2["metadata"]["Name"] == "TestManor"

    # Verify exact block state at every coordinate
    for x in range(3):
        for y in range(4):
            for z in range(5):
                expected_str = palette_in[int(grid[x, y, z])].to_string()
                got_str = parsed_v2["inv_palette"][int(parsed_v2["grid"][x, y, z])]
                assert got_str == expected_str

    raw_v3 = export_schem_v3(grid, palette_in, offset=(0, 1, 0), metadata={"Name": "TestV3"})
    parsed_v3 = read_schem(raw_v3)
    assert parsed_v3["version"] == 3
    assert parsed_v3["palette"]["minecraft:air"] == 0
    assert (parsed_v3["width"], parsed_v3["height"], parsed_v3["length"]) == (3, 4, 5)
    for x in range(3):
        for y in range(4):
            for z in range(5):
                expected_str = palette_in[int(grid[x, y, z])].to_string()
                got_str = parsed_v3["inv_palette"][int(parsed_v3["grid"][x, y, z])]
                assert got_str == expected_str


def test_schem_validation_errors() -> None:
    empty = np.zeros((0, 2, 2), dtype=np.int32)
    with pytest.raises(SchematicExportError):
        export_schem_v2(empty, ["minecraft:air"])

    bad_idx = np.ones((2, 2, 2), dtype=np.int32) * 9
    with pytest.raises(SchematicExportError):
        export_schem_v2(bad_idx, ["minecraft:air"])
