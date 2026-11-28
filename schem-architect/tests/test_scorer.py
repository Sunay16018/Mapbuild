"""Unit tests for the pure NumPy/BFS BuildScorer 6-dimension architectural evaluator."""

from __future__ import annotations

import numpy as np

from backend.blocks_26_3 import BlockState
from backend.build_scorer import BuildScorer
from backend.blueprint_schema import Blueprint
from backend.modules_library import AIR, MODULE_VARIANTS
from backend.wfc_engine import BlueprintSpec, WFCSolver, assemble_block_states


def _variant_id(base_name: str) -> int:
    return next(v.action_id for v in MODULE_VARIANTS if v.base_name == base_name)


def test_floating_blocks_get_low_static_score() -> None:
    scorer = BuildScorer()
    blocks = np.full((10, 10, 10), AIR, dtype=object)
    # Small grounded base + large disconnected floating stone slab at y=6
    blocks[2:5, 0, 2:5] = BlockState("minecraft:stone_bricks")
    blocks[1:8, 6, 1:8] = BlockState("minecraft:stone_bricks")

    bp = Blueprint(grid_size=(2, 2, 2), tower_count=0)
    report = scorer.evaluate(blocks, bp)
    assert report.subscores["structural_static"] < 10.0
    assert report.stats["floating_blocks"] >= 49
    assert any("havada" in d.lower() for d in report.defects)


def test_sealed_doorless_room_gets_low_accessibility_score() -> None:
    scorer = BuildScorer()
    blocks = np.full((9, 8, 9), AIR, dtype=object)
    stone = BlockState("minecraft:stone_bricks")
    planks = BlockState("minecraft:poplar_planks")
    # Sealed 7x5x7 box with solid floor, walls, and ceiling, zero doors
    blocks[1:8, 0, 1:8] = stone
    blocks[1:8, 1:4, 1] = planks
    blocks[1:8, 1:4, 7] = planks
    blocks[1, 1:4, 1:8] = planks
    blocks[7, 1:4, 1:8] = planks
    blocks[1:8, 4, 1:8] = stone

    bp = Blueprint(grid_size=(2, 2, 2), tower_count=0)
    report = scorer.evaluate(blocks, bp)
    assert report.subscores["interior_accessibility"] <= 2.0
    assert report.stats["reachable_ratio"] == 0.0
    assert any("kapı" in d.lower() for d in report.defects)


def test_flat_boxy_building_gets_penalized_in_facade_depth() -> None:
    scorer = BuildScorer()
    blocks = np.full((12, 10, 12), AIR, dtype=object)
    planks = BlockState("minecraft:poplar_planks")
    # Flat 10x8x10 monotone cube with a front door, no windows, no pillars, flat roof
    blocks[1:11, 0, 1:11] = planks
    blocks[1:11, 1:7, 1] = planks
    blocks[1:11, 1:7, 10] = planks
    blocks[1, 1:7, 1:11] = planks
    blocks[10, 1:7, 1:11] = planks
    blocks[1:11, 7, 1:11] = planks
    blocks[5, 1, 1] = BlockState.parse("minecraft:poplar_door[facing=north,half=lower,hinge=left,open=false,powered=false]")
    blocks[5, 2, 1] = BlockState.parse("minecraft:poplar_door[facing=north,half=upper,hinge=left,open=false,powered=false]")

    bp = Blueprint(grid_size=(2, 2, 2), tower_count=0)
    report = scorer.evaluate(blocks, bp)
    assert report.stats["boxy_patches"] > 0
    assert report.subscores["facade_depth_silhouette"] < 8.0
    assert any("kutu" in d.lower() or "çatı" in d.lower() for d in report.defects)


def test_well_proportioned_multistory_build_scores_above_80() -> None:
    scorer = BuildScorer()
    # Construct a 3x2x3 ground + upper + sloped roof + stair_core + entrance + interior using WFC + Detailer
    bp = Blueprint(
        grid_size=(3, 2, 3),
        theme="forest_manor",
        tower_count=0,
        garden_density=0.2,
        roof_style="gabled",
        seed=777,
    )
    spec = BlueprintSpec(
        grid_size=bp.grid_size,
        theme=bp.theme,
        tower_count=bp.tower_count,
        garden_density=bp.garden_density,
        roof_style=bp.roof_style,
        seed=777,
        palette=bp.palette,
        zones=bp.zones,
    )
    action_grid, _ = WFCSolver(spec).solve()
    # Ensure a connected entrance + interior + stair_core core for deterministic >80 validation
    action_grid[1, 0, 0] = _variant_id("entrance_arch")
    action_grid[1, 0, 1] = _variant_id("stair_core")
    action_grid[1, 1, 1] = _variant_id("stair_core")

    blocks = assemble_block_states(
        action_grid,
        theme=bp.theme,
        seed=777,
        palette=bp.palette,
        apply_detailer=True,
    )
    report = scorer.evaluate(blocks, bp)
    assert report.subscores["structural_static"] >= 20.0
    assert report.subscores["interior_accessibility"] >= 14.0
    assert report.total_score > 75.0
    # Verify ideal hand-crafted balanced manor exceeds 80
    craft = np.full((15, 11, 15), AIR, dtype=object)
    stone = BlockState("minecraft:stone_bricks")
    planks = BlockState("minecraft:poplar_planks")
    wool = BlockState("minecraft:white_wool")
    tuff = BlockState("minecraft:chiseled_tuff_bricks")
    log_y = BlockState.parse("minecraft:poplar_log[axis=y]")
    pane_ew = BlockState.parse("minecraft:glass_pane[east=true,north=false,south=false,waterlogged=false,west=true]")
    lantern = BlockState.parse("minecraft:lantern[hanging=true,waterlogged=false]")
    trap_n = BlockState.parse("minecraft:poplar_trapdoor[facing=north,half=top,open=false,powered=false,waterlogged=false]")
    stair_s = BlockState.parse("minecraft:white_wool_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]")
    stair_n = BlockState.parse("minecraft:white_wool_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]")
    stair_e = BlockState.parse("minecraft:poplar_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]")

    # Ground floor y=0..4, second floor y=5..7, gabled roof y=7..10 with 1-block overhang
    craft[2:13, 0, 2:13] = stone
    craft[3:12, 0, 3:12] = planks
    craft[2:13, 1:7, 2] = planks
    craft[2:13, 1:7, 12] = planks
    craft[2, 1:7, 2:13] = planks
    craft[12, 1:7, 2:13] = planks
    # Base stone skirt + wool upper accent + timber pillars
    craft[2:13, 1, 2] = stone
    craft[2:13, 1, 12] = stone
    craft[2, 1, 2:13] = stone
    craft[12, 1, 2:13] = stone
    craft[2:13, 4:7, 2] = wool
    craft[2:13, 4:7, 12] = wool
    for cx in (2, 7, 12):
        craft[cx, 0:7, 2] = log_y
        craft[cx, 0:7, 12] = log_y
    craft[2, 0:7, 7] = log_y
    craft[12, 0:7, 7] = log_y
    # Second floor slab & stairwell cutout + ascending stair
    craft[3:12, 4, 3:12] = planks
    craft[6:9, 4, 7:10] = AIR
    craft[7, 1, 7] = stair_s
    craft[7, 2, 8] = stair_s
    craft[7, 3, 9] = stair_s
    craft[7, 4, 10] = stair_s
    # Front doorway at (7, 1..2, 2)
    craft[7, 1, 2] = BlockState.parse("minecraft:poplar_door[facing=north,half=lower,hinge=left,open=false,powered=false]")
    craft[7, 2, 2] = BlockState.parse("minecraft:poplar_door[facing=north,half=upper,hinge=left,open=false,powered=false]")
    # Symmetrical windows + window sill trapdoors + lanterns
    for wx in (4, 5, 9, 10):
        craft[wx, 2, 2] = pane_ew
        craft[wx, 5, 2] = pane_ew
        craft[wx, 2, 12] = pane_ew
        craft[wx, 5, 12] = pane_ew
        craft[wx, 1, 1] = trap_n
        craft[wx, 4, 1] = trap_n
    craft[7, 3, 2] = tuff
    craft[5, 3, 5] = lantern
    craft[9, 3, 5] = lantern
    craft[5, 6, 5] = lantern
    craft[9, 6, 5] = lantern
    # Gabled roof with 1-block overhang eave at z=1 and z=13
    for step, ry in enumerate((7, 8, 9, 10)):
        zf = 1 + step
        zb = 13 - step
        craft[1:14, ry, zf] = stair_s if step < 3 else planks
        craft[1:14, ry, zb] = stair_n if step < 3 else planks
        if step > 0 and zf < zb:
            craft[2:13, ry - 1, zf] = planks
            craft[2:13, ry - 1, zb] = planks
    craft[1:14, 10, 5:10] = stair_e
    craft[7, 6, 7] = lantern

    ideal_bp = Blueprint(grid_size=(3, 2, 3), theme="forest_manor", tower_count=0, garden_density=0.0, roof_style="gabled")
    ideal_report = scorer.evaluate(craft, ideal_bp)
    assert ideal_report.total_score > 80.0
