"""Tests for 26.3 block states, validation, rotation, mirroring, and bed pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.blocks_26_3 import (
    BlockState,
    BlockValidationError,
    clear_vanilla_report,
    load_vanilla_report,
    mirror_state,
    resolve_with_fallback,
    rotate_coords,
    rotate_module,
    rotate_state,
    validate,
    validate_bed_pairs,
)


def test_blockstate_parse_deterministic() -> None:
    s1 = BlockState.parse("poplar_stairs[shape=outer_left,facing=north,half=bottom,waterlogged=false]")
    s2 = BlockState.parse("minecraft:poplar_stairs[waterlogged=false,half=bottom,facing=north,shape=outer_left]")
    assert s1 == s2
    assert s1.to_string() == (
        "minecraft:poplar_stairs[facing=north,half=bottom,shape=outer_left,waterlogged=false]"
    )
    s3 = s1.with_props(facing="east")
    assert s3.get("facing") == "east"
    assert s1.get("facing") == "north"


def test_mandatory_blocks_and_red_poplar_leaves_rule() -> None:
    valid_samples = [
        "minecraft:poplar_log[axis=y]",
        "minecraft:stripped_poplar_log[axis=x]",
        "minecraft:poplar_planks",
        "minecraft:poplar_stairs[facing=south,half=top,shape=straight,waterlogged=false]",
        "minecraft:poplar_slab[type=bottom]",
        "minecraft:poplar_trapdoor[facing=east,half=top,open=true]",
        "minecraft:poplar_door[facing=west,half=lower,hinge=left,open=false,powered=false]",
        "minecraft:white_wool_stairs[facing=north,half=bottom,shape=straight]",
        "minecraft:gray_concrete_stairs[facing=east,half=bottom,shape=inner_left]",
        "minecraft:red_poplar_leaves[distance=1,persistent=true]",
        "minecraft:shelf_mushroom[facing=north]",
        "minecraft:straw_bed[facing=north,part=head]",
        "minecraft:copper_grate[waterlogged=false]",
        "minecraft:chiseled_tuff_bricks",
        "minecraft:lantern[hanging=true]",
    ]
    for raw in valid_samples:
        validate(BlockState.parse(raw))

    with pytest.raises(BlockValidationError):
        validate(BlockState.parse("minecraft:red_poplar_leaves[distance=1,persistent=false]"))
    with pytest.raises(BlockValidationError):
        validate(BlockState.parse("minecraft:red_poplar_leaves[distance=1]"))
    with pytest.raises(BlockValidationError):
        validate(BlockState.parse("minecraft:nonexistent_block"))
    with pytest.raises(BlockValidationError):
        validate(BlockState.parse("minecraft:poplar_log[axis=diagonal]"))


def test_four_rotations_return_to_original() -> None:
    samples = [
        BlockState.parse("minecraft:poplar_log[axis=x]"),
        BlockState.parse("minecraft:poplar_stairs[facing=north,half=bottom,shape=inner_left]"),
        BlockState.parse("minecraft:poplar_door[facing=east,half=lower,hinge=right,open=false]"),
        BlockState.parse("minecraft:glass_pane[north=true,east=false,south=true,west=false]"),
    ]
    for st in samples:
        cur = st
        for _ in range(4):
            cur = rotate_state(cur, 90)
        assert cur == st
        assert rotate_state(rotate_state(st, 90), 270) == st
        assert rotate_state(rotate_state(st, 180), 180) == st


def test_rotation_tables_stairs_door_log() -> None:
    stairs = BlockState.parse("minecraft:poplar_stairs[facing=north,half=bottom,shape=inner_left]")
    assert rotate_state(stairs, 90).to_string() == (
        "minecraft:poplar_stairs[facing=east,half=bottom,shape=inner_left]"
    )
    assert rotate_state(stairs, 180).get("facing") == "south"
    assert rotate_state(stairs, 270).get("facing") == "west"
    assert rotate_state(stairs, 90).get("shape") == "inner_left"

    door = BlockState.parse("minecraft:poplar_door[facing=east,half=lower,hinge=left]")
    assert rotate_state(door, 90).get("facing") == "south"
    assert rotate_state(door, 90).get("hinge") == "left"

    log_x = BlockState.parse("minecraft:poplar_log[axis=x]")
    log_y = BlockState.parse("minecraft:poplar_log[axis=y]")
    assert rotate_state(log_x, 90).get("axis") == "z"
    assert rotate_state(log_x, 180).get("axis") == "x"
    assert rotate_state(log_y, 90).get("axis") == "y"


def test_mirror_state() -> None:
    stairs = BlockState.parse("minecraft:poplar_stairs[facing=east,half=bottom,shape=outer_left]")
    mx = mirror_state(stairs, "x")
    assert mx.get("facing") == "west"
    assert mx.get("shape") == "outer_right"

    door = BlockState.parse("minecraft:poplar_door[facing=north,half=lower,hinge=left]")
    mz = mirror_state(door, "z")
    assert mz.get("facing") == "south"
    assert mz.get("hinge") == "right"


def test_rotate_coords_and_bed_pairs() -> None:
    size = (4, 3, 6)
    p = (1, 2, 0)
    cur = p
    cur_size = size
    for _ in range(4):
        cur = rotate_coords(*cur, cur_size, 90)
        w, h, l = cur_size
        cur_size = (l, h, w)
    assert cur == p

    # Valid bed pair in 5x5x5 array
    arr = np.full((5, 5, 5), BlockState("minecraft:air"), dtype=object)
    arr[2, 1, 2] = BlockState.parse("minecraft:straw_bed[facing=north,part=foot]")
    arr[2, 1, 1] = BlockState.parse("minecraft:straw_bed[facing=north,part=head]")
    validate_bed_pairs(arr)

    rot90 = rotate_module(arr, 90)
    validate_bed_pairs(rot90)
    # Foot moved to (5-1-2, 1, 2) = (2, 1, 2), head moved to (5-1-1, 1, 2) = (3, 1, 2) facing east
    assert rot90[2, 1, 2] == BlockState.parse("minecraft:straw_bed[facing=east,part=foot]")
    assert rot90[3, 1, 2] == BlockState.parse("minecraft:straw_bed[facing=east,part=head]")

    # Lone half bed must fail
    bad = np.full((5, 5, 5), BlockState("minecraft:air"), dtype=object)
    bad[2, 1, 2] = BlockState.parse("minecraft:straw_bed[facing=north,part=foot]")
    with pytest.raises(BlockValidationError):
        validate_bed_pairs(bad)


def test_vanilla_report_fallback(tmp_path: Path) -> None:
    clear_vanilla_report()
    report = {
        "minecraft:stone_bricks": {"properties": {}},
        "minecraft:air": {"properties": {}},
    }
    p = tmp_path / "blocks.json"
    p.write_text(json.dumps(report), encoding="utf-8")
    load_vanilla_report(p)
    try:
        fb = resolve_with_fallback(BlockState.parse("minecraft:shelf_mushroom[facing=north]"))
        assert fb == BlockState("minecraft:stone_bricks")
    finally:
        clear_vanilla_report()
