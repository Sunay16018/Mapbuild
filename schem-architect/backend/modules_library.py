"""Slot-abstracted 5x5x5 architectural modules library, DynamicPalette resolver, and Master Builder ArchitecturalDetailer."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .blocks_26_3 import BLOCK_CATALOG, BlockState, rotate_coords, rotate_module, validate, validate_bed_pairs
from .blueprint_schema import DynamicPalette, resolve_palette_for_theme

FACES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
OPPOSITE_FACE = {
    "+X": "-X",
    "-X": "+X",
    "+Y": "-Y",
    "-Y": "+Y",
    "+Z": "-Z",
    "-Z": "+Z",
}

# Semantic slot tokens used by modules_library & DynamicPalette resolver
SLOT_FOUNDATION = "$FOUNDATION"
SLOT_WALL_MAIN = "$WALL_MAIN"
SLOT_WALL_VAR = "$WALL_VAR"
SLOT_ROOF_MAIN = "$ROOF_MAIN"
SLOT_ROOF_TRIM = "$ROOF_TRIM"
SLOT_ACCENT = "$ACCENT"
SLOT_WINDOW = "$WINDOW"

AIR = BlockState("minecraft:air")
POPLAR_LOG_Y = BlockState.parse("minecraft:poplar_log[axis=y]")
POPLAR_LOG_X = BlockState.parse("minecraft:poplar_log[axis=x]")
POPLAR_LOG_Z = BlockState.parse("minecraft:poplar_log[axis=z]")
STRIPPED_POPLAR_Y = BlockState.parse("minecraft:stripped_poplar_log[axis=y]")
POPLAR_PLANKS = BlockState("minecraft:poplar_planks")
POPLAR_SLAB_BOT = BlockState.parse("minecraft:poplar_slab[type=bottom,waterlogged=false]")
POPLAR_SLAB_TOP = BlockState.parse("minecraft:poplar_slab[type=top,waterlogged=false]")
STONE_BRICKS = BlockState("minecraft:stone_bricks")
MOSSY_BRICKS = BlockState("minecraft:mossy_stone_bricks")
CRACKED_BRICKS = BlockState("minecraft:cracked_stone_bricks")
TUFF_CHISELED = BlockState("minecraft:chiseled_tuff_bricks")
TUFF_BRICKS = BlockState("minecraft:tuff_bricks")
COPPER_GRATE = BlockState.parse("minecraft:copper_grate[waterlogged=false]")
COPPER_BLOCK = BlockState("minecraft:copper_block")
CUT_COPPER = BlockState("minecraft:cut_copper")
OXIDIZED_COPPER = BlockState("minecraft:oxidized_copper")
WHITE_WOOL = BlockState("minecraft:white_wool")
GRAY_CONCRETE = BlockState("minecraft:gray_concrete")
BOOKSHELF = BlockState("minecraft:bookshelf")
LANTERN_HANG = BlockState.parse("minecraft:lantern[hanging=true,waterlogged=false]")
LANTERN_STAND = BlockState.parse("minecraft:lantern[hanging=false,waterlogged=false]")
CAMPFIRE_LIT = BlockState.parse("minecraft:campfire[facing=south,lit=true,signal_fire=false,waterlogged=false]")
RED_LEAVES = BlockState.parse("minecraft:red_poplar_leaves[distance=1,persistent=true,waterlogged=false]")
SHELF_MUSHROOM_N = BlockState.parse("minecraft:shelf_mushroom[facing=north]")
SHELF_MUSHROOM_E = BlockState.parse("minecraft:shelf_mushroom[facing=east]")
MOSS_BLOCK = BlockState("minecraft:moss_block")
GRASS_BLOCK = BlockState.parse("minecraft:grass_block[snowy=false]")
FLOWER_POT = BlockState("minecraft:flower_pot")
GLASS_PANE_EW = BlockState.parse("minecraft:glass_pane[east=true,north=false,south=false,waterlogged=false,west=true]")
OAK_FENCE_EW = BlockState.parse("minecraft:oak_fence[east=true,north=false,south=false,waterlogged=false,west=true]")


def _empty_grid() -> np.ndarray:
    return np.full((5, 5, 5), AIR, dtype=object)


def _empty_slots() -> np.ndarray:
    return np.full((5, 5, 5), None, dtype=object)


def _fill_floor(g: np.ndarray, s: np.ndarray, y: int, block: BlockState, slot: str | None = None) -> None:
    g[:, y, :] = block
    if slot is not None:
        s[:, y, :] = slot


@dataclass(frozen=True)
class BaseModule:
    """Base 5x5x5 slot-abstracted architectural module before rotation expansion."""

    name: str
    blocks: np.ndarray
    slots: np.ndarray
    sockets: dict[str, str]
    weight: float = 1.0
    tags: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ModuleVariant:
    """A concrete rotated variant of a BaseModule (action in WFC/RL)."""

    action_id: int
    base_name: str
    rotation: int
    blocks: np.ndarray
    slots: np.ndarray
    sockets: dict[str, str]
    weight: float
    tags: frozenset[str]
    signature: str


def _rotate_socket_label(label: str, rot: int) -> str:
    if "@" not in label:
        return label
    prefix, angle_str = label.split("@", 1)
    new_angle = (int(angle_str) + rot) % 360
    return f"{prefix}@{new_angle}"


def rotate_sockets(sockets: dict[str, str], rot: int) -> dict[str, str]:
    """Rotate 6-face sockets clockwise around Y by 0/90/180/270 deg."""
    if rot == 0:
        return dict(sockets)
    if rot == 90:
        return {
            "+X": sockets["-Z"],
            "+Z": sockets["+X"],
            "-X": sockets["+Z"],
            "-Z": sockets["-X"],
            "+Y": _rotate_socket_label(sockets["+Y"], 90),
            "-Y": _rotate_socket_label(sockets["-Y"], 90),
        }
    if rot == 180:
        return {
            "+X": sockets["-X"],
            "+Z": sockets["-Z"],
            "-X": sockets["+X"],
            "-Z": sockets["+Z"],
            "+Y": _rotate_socket_label(sockets["+Y"], 180),
            "-Y": _rotate_socket_label(sockets["-Y"], 180),
        }
    if rot == 270:
        return {
            "+X": sockets["+Z"],
            "+Z": sockets["-X"],
            "-X": sockets["-Z"],
            "-Z": sockets["+X"],
            "+Y": _rotate_socket_label(sockets["+Y"], 270),
            "-Y": _rotate_socket_label(sockets["-Y"], 270),
        }
    raise ValueError(f"Invalid rotation: {rot}")


def _rotate_slots(slots3d: np.ndarray, rot: int) -> np.ndarray:
    if rot == 0:
        return slots3d.copy()
    w, h, length = slots3d.shape
    out = np.empty_like(slots3d)
    for x in range(w):
        for y in range(h):
            for z in range(length):
                nx, ny, nz = rotate_coords(x, y, z, (w, h, length), rot)
                out[nx, ny, nz] = slots3d[x, y, z]
    return out


_SYMMETRIC_SOCKETS = frozenset({
    "air",
    "ground",
    "int",
    "int_v",
    "roof_in",
    "tower_v",
    "garden",
})

_FLIP_PAIRS = {
    ("wall_e", "wall_eF"),
    ("wall_eF", "wall_e"),
    ("roof_e", "roof_eF"),
    ("roof_eF", "roof_e"),
}


def sockets_compatible(sock_a: str, sock_b: str) -> bool:
    """Return True if two touching opposite-face sockets form a valid connection."""
    if (sock_a, sock_b) in _FLIP_PAIRS:
        return True
    if sock_a == sock_b and sock_a in _SYMMETRIC_SOCKETS:
        return True
    if {sock_a, sock_b} == {"air", "garden"}:
        return True
    if {sock_a, sock_b} == {"air", "roof_in"}:
        return True
    if "@" in sock_a and "@" in sock_b:
        pa, ra = sock_a.split("@", 1)
        pb, rb = sock_b.split("@", 1)
        if ra == rb:
            pair = {pa, pb}
            if pair in (
                {"wall_top", "wall_base"},
                {"wall_top", "roof_mount"},
                {"corner_top", "corner_base"},
                {"corner_top", "roof_corner_mount"},
                {"stair_top", "stair_base"},
            ):
                return True
    return False


def _build_base_modules() -> list[BaseModule]:
    modules: list[BaseModule] = []

    # 1. foundation_floor
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, STONE_BRICKS, SLOT_FOUNDATION)
    g[1:4, 0, 1:4] = POPLAR_PLANKS
    s[1:4, 0, 1:4] = SLOT_WALL_MAIN
    modules.append(BaseModule(
        name="foundation_floor",
        blocks=g,
        slots=s,
        sockets={"+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "ground"},
        weight=1.4,
        tags=frozenset({"interior", "ground_only", "floor"}),
    ))

    # 2. wall_window (-Z exterior)
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[:, 0:5, 0] = POPLAR_PLANKS
    s[:, 0:5, 0] = SLOT_WALL_MAIN
    g[0, :, 0] = POPLAR_LOG_Y
    g[4, :, 0] = POPLAR_LOG_Y
    g[:, 0, 0] = STONE_BRICKS
    s[:, 0, 0] = SLOT_FOUNDATION
    g[:, 4, 0] = POPLAR_LOG_X
    g[1:4, 2:4, 0] = GLASS_PANE_EW
    s[1:4, 2:4, 0] = SLOT_WINDOW
    g[2, 1, 0] = TUFF_CHISELED
    s[2, 1, 0] = SLOT_ACCENT
    modules.append(BaseModule(
        name="wall_window",
        blocks=g,
        slots=s,
        sockets={
            "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air",
            "+Y": "wall_top@0", "-Y": "wall_base@0",
        },
        weight=1.6,
        tags=frozenset({"exterior", "wall"}),
    ))

    # 3. wall_solid (-Z exterior) with structural buttress relief
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[:, :, 0] = STONE_BRICKS
    s[:, :, 0] = SLOT_FOUNDATION
    g[0, :, 0] = POPLAR_LOG_Y
    g[4, :, 0] = POPLAR_LOG_Y
    g[:, 4, 0] = TUFF_CHISELED
    s[:, 4, 0] = SLOT_ACCENT
    g[2, 1:4, 0] = TUFF_CHISELED
    s[2, 1:4, 0] = SLOT_WALL_VAR
    g[2, 2, 0] = TUFF_CHISELED
    s[2, 2, 0] = SLOT_ACCENT
    modules.append(BaseModule(
        name="wall_solid",
        blocks=g,
        slots=s,
        sockets={
            "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air",
            "+Y": "wall_top@0", "-Y": "wall_base@0",
        },
        weight=1.1,
        tags=frozenset({"exterior", "wall"}),
    ))

    # 4. wall_timber_frame (-Z exterior)
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[:, :, 0] = WHITE_WOOL
    s[:, :, 0] = SLOT_WALL_VAR
    g[0, :, 0] = POPLAR_LOG_Y
    g[4, :, 0] = POPLAR_LOG_Y
    g[:, 0, 0] = STONE_BRICKS
    s[:, 0, 0] = SLOT_FOUNDATION
    g[:, 4, 0] = POPLAR_LOG_X
    g[2, 1:4, 0] = STRIPPED_POPLAR_Y
    g[1, 2, 0] = GLASS_PANE_EW
    s[1, 2, 0] = SLOT_WINDOW
    g[3, 2, 0] = GLASS_PANE_EW
    s[3, 2, 0] = SLOT_WINDOW
    modules.append(BaseModule(
        name="wall_timber_frame",
        blocks=g,
        slots=s,
        sockets={
            "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air",
            "+Y": "wall_top@0", "-Y": "wall_base@0",
        },
        weight=1.4,
        tags=frozenset({"exterior", "wall"}),
    ))

    # 5. entrance_arch (-Z exterior)
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, STONE_BRICKS, SLOT_FOUNDATION)
    g[:, :, 0] = STONE_BRICKS
    s[:, :, 0] = SLOT_FOUNDATION
    g[0, :, 0] = POPLAR_LOG_Y
    g[4, :, 0] = POPLAR_LOG_Y
    g[1:4, 1:4, 0] = AIR
    s[1:4, 1:4, 0] = None
    g[1, 3, 0] = BlockState.parse("minecraft:poplar_stairs[facing=west,half=top,shape=straight,waterlogged=false]")
    s[1, 3, 0] = SLOT_ROOF_TRIM
    g[3, 3, 0] = BlockState.parse("minecraft:poplar_stairs[facing=east,half=top,shape=straight,waterlogged=false]")
    s[3, 3, 0] = SLOT_ROOF_TRIM
    g[2, 1, 0] = BlockState.parse("minecraft:poplar_door[facing=north,half=lower,hinge=left,open=false,powered=false]")
    g[2, 2, 0] = BlockState.parse("minecraft:poplar_door[facing=north,half=upper,hinge=left,open=false,powered=false]")
    g[2, 3, 1] = LANTERN_HANG
    modules.append(BaseModule(
        name="entrance_arch",
        blocks=g,
        slots=s,
        sockets={
            "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air",
            "+Y": "wall_top@0", "-Y": "wall_base@0",
        },
        weight=1.0,
        tags=frozenset({"exterior", "entrance", "ground_only"}),
    ))

    # 6. corner_pillar (-Z and -X exterior)
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[:, :, 0] = STONE_BRICKS
    s[:, :, 0] = SLOT_FOUNDATION
    g[0, :, :] = STONE_BRICKS
    s[0, :, :] = SLOT_FOUNDATION
    g[:, 1:4, 0] = POPLAR_PLANKS
    s[:, 1:4, 0] = SLOT_WALL_MAIN
    g[0, 1:4, :] = POPLAR_PLANKS
    s[0, 1:4, :] = SLOT_WALL_MAIN
    g[0, :, 0] = POPLAR_LOG_Y
    g[4, :, 0] = POPLAR_LOG_Y
    g[0, :, 4] = POPLAR_LOG_Y
    g[:, 4, 0] = TUFF_CHISELED
    s[:, 4, 0] = SLOT_ACCENT
    g[0, 4, :] = TUFF_CHISELED
    s[0, 4, :] = SLOT_ACCENT
    g[2, 2, 0] = GLASS_PANE_EW
    s[2, 2, 0] = SLOT_WINDOW
    g[0, 2, 2] = BlockState.parse("minecraft:glass_pane[east=false,north=true,south=true,waterlogged=false,west=false]")
    s[0, 2, 2] = SLOT_WINDOW
    modules.append(BaseModule(
        name="corner_pillar",
        blocks=g,
        slots=s,
        sockets={
            "+X": "wall_e", "-X": "air", "+Z": "wall_eF", "-Z": "air",
            "+Y": "corner_top@0", "-Y": "corner_base@0",
        },
        weight=1.35,
        tags=frozenset({"exterior", "corner"}),
    ))

    # 7. interior_library
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[1:4, 1:4, 1] = BOOKSHELF
    g[2, 1, 3] = BlockState.parse("minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]")
    s[2, 1, 3] = SLOT_ROOF_TRIM
    g[2, 4, 2] = LANTERN_HANG
    modules.append(BaseModule(
        name="interior_library",
        blocks=g,
        slots=s,
        sockets={"+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v"},
        weight=1.1,
        tags=frozenset({"interior"}),
    ))

    # 8. interior_hearth
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[1:4, 1:4, 1] = TUFF_CHISELED
    s[1:4, 1:4, 1] = SLOT_ACCENT
    g[2, 1:3, 1] = AIR
    s[2, 1:3, 1] = None
    g[2, 1, 1] = CAMPFIRE_LIT
    g[1, 1, 3] = BlockState.parse("minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]")
    s[1, 1, 3] = SLOT_ROOF_TRIM
    g[3, 1, 3] = BlockState.parse("minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]")
    s[3, 1, 3] = SLOT_ROOF_TRIM
    g[2, 4, 3] = LANTERN_HANG
    modules.append(BaseModule(
        name="interior_hearth",
        blocks=g,
        slots=s,
        sockets={"+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v"},
        weight=1.0,
        tags=frozenset({"interior"}),
    ))

    # 9. interior_bedroom
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[2, 1, 2] = BlockState.parse("minecraft:straw_bed[facing=north,occupied=false,part=foot]")
    g[2, 1, 1] = BlockState.parse("minecraft:straw_bed[facing=north,occupied=false,part=head]")
    g[1, 1, 1] = POPLAR_PLANKS
    s[1, 1, 1] = SLOT_WALL_VAR
    g[1, 2, 1] = LANTERN_STAND
    g[3, 1, 1] = BOOKSHELF
    modules.append(BaseModule(
        name="interior_bedroom",
        blocks=g,
        slots=s,
        sockets={"+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v"},
        weight=1.0,
        tags=frozenset({"interior"}),
    ))

    # 10. interior_hall
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[2, 4, 2] = LANTERN_HANG
    g[0, 1:5, 0] = STRIPPED_POPLAR_Y
    g[4, 1:5, 4] = STRIPPED_POPLAR_Y
    modules.append(BaseModule(
        name="interior_hall",
        blocks=g,
        slots=s,
        sockets={"+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v"},
        weight=1.2,
        tags=frozenset({"interior"}),
    ))

    # 11. stair_core
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    g[2, 0:5, 2] = STRIPPED_POPLAR_Y
    g[1, 1, 2] = BlockState.parse("minecraft:poplar_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]")
    s[1, 1, 2] = SLOT_ROOF_TRIM
    g[1, 2, 1] = POPLAR_SLAB_BOT
    g[2, 2, 1] = BlockState.parse("minecraft:poplar_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]")
    s[2, 2, 1] = SLOT_ROOF_TRIM
    g[3, 3, 1] = POPLAR_SLAB_BOT
    g[3, 3, 2] = BlockState.parse("minecraft:poplar_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]")
    s[3, 3, 2] = SLOT_ROOF_TRIM
    g[3, 4, 3] = POPLAR_SLAB_BOT
    g[2, 4, 3] = BlockState.parse("minecraft:poplar_stairs[facing=west,half=bottom,shape=straight,waterlogged=false]")
    s[2, 4, 3] = SLOT_ROOF_TRIM
    modules.append(BaseModule(
        name="stair_core",
        blocks=g,
        slots=s,
        sockets={"+X": "int", "-X": "int", "+Z": "int", "-Z": "int", "+Y": "int_v", "-Y": "int_v"},
        weight=1.2,
        tags=frozenset({"interior", "stairs"}),
    ))

    # 12. tower_body
    g, s = _empty_grid(), _empty_slots()
    for y in range(5):
        g[1:4, y, 0] = TUFF_BRICKS
        s[1:4, y, 0] = SLOT_FOUNDATION if y < 2 else SLOT_WALL_MAIN
        g[1:4, y, 4] = TUFF_BRICKS
        s[1:4, y, 4] = SLOT_FOUNDATION if y < 2 else SLOT_WALL_MAIN
        g[0, y, 1:4] = TUFF_BRICKS
        s[0, y, 1:4] = SLOT_FOUNDATION if y < 2 else SLOT_WALL_MAIN
        g[4, y, 1:4] = TUFF_BRICKS
        s[4, y, 1:4] = SLOT_FOUNDATION if y < 2 else SLOT_WALL_MAIN
    _fill_floor(g, s, 0, STONE_BRICKS, SLOT_FOUNDATION)
    g[2, 2, 0] = COPPER_GRATE
    s[2, 2, 0] = SLOT_WINDOW
    g[2, 2, 4] = COPPER_GRATE
    s[2, 2, 4] = SLOT_WINDOW
    g[0, 2, 2] = COPPER_GRATE
    s[0, 2, 2] = SLOT_WINDOW
    g[2, 1:5, 2] = STRIPPED_POPLAR_Y
    modules.append(BaseModule(
        name="tower_body",
        blocks=g,
        slots=s,
        sockets={"+X": "air", "-X": "air", "+Z": "air", "-Z": "air", "+Y": "tower_v", "-Y": "tower_v"},
        weight=0.75,
        tags=frozenset({"tower", "exterior"}),
    ))

    # 13. tower_crown
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, TUFF_CHISELED, SLOT_ACCENT)
    g[1:4, 1, 0] = TUFF_BRICKS
    s[1:4, 1, 0] = SLOT_WALL_VAR
    g[1:4, 1, 4] = TUFF_BRICKS
    s[1:4, 1, 4] = SLOT_WALL_VAR
    g[0, 1, 1:4] = TUFF_BRICKS
    s[0, 1, 1:4] = SLOT_WALL_VAR
    g[4, 1, 1:4] = TUFF_BRICKS
    s[4, 1, 1:4] = SLOT_WALL_VAR
    for cx, cz in ((0, 1), (0, 3), (4, 1), (4, 3), (1, 0), (3, 0), (1, 4), (3, 4)):
        g[cx, 2, cz] = TUFF_CHISELED
        s[cx, 2, cz] = SLOT_ACCENT
    g[2, 1:4, 2] = COPPER_BLOCK
    s[2, 1:4, 2] = SLOT_ACCENT
    g[2, 4, 2] = LANTERN_STAND
    g[1, 2, 0] = COPPER_GRATE
    s[1, 2, 0] = SLOT_WINDOW
    modules.append(BaseModule(
        name="tower_crown",
        blocks=g,
        slots=s,
        sockets={"+X": "air", "-X": "air", "+Z": "air", "-Z": "air", "+Y": "air", "-Y": "tower_v"},
        weight=0.7,
        tags=frozenset({"tower", "roof", "exterior"}),
    ))

    # 14. roof_sloped (-Z slope)
    g, s = _empty_grid(), _empty_slots()
    for z in range(5):
        y = min(z, 4)
        st = BlockState.parse("minecraft:white_wool_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]")
        g[:, y, z] = st
        s[:, y, z] = SLOT_ROOF_MAIN
        if y > 0:
            g[:, y - 1, z] = POPLAR_PLANKS
            s[:, y - 1, z] = SLOT_WALL_MAIN
    g[0, 0, 0] = BlockState.parse("minecraft:poplar_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]")
    s[0, 0, 0] = SLOT_ROOF_TRIM
    g[4, 0, 0] = BlockState.parse("minecraft:poplar_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]")
    s[4, 0, 0] = SLOT_ROOF_TRIM
    modules.append(BaseModule(
        name="roof_sloped",
        blocks=g,
        slots=s,
        sockets={
            "+X": "roof_e", "-X": "roof_eF", "+Z": "roof_in", "-Z": "air",
            "+Y": "air", "-Y": "roof_mount@0",
        },
        weight=1.35,
        tags=frozenset({"roof", "exterior"}),
    ))

    # 15. roof_corner (-Z and -X exterior)
    g, s = _empty_grid(), _empty_slots()
    st_s = BlockState.parse("minecraft:white_wool_stairs[facing=south,half=bottom,shape=straight,waterlogged=false]")
    st_e = BlockState.parse("minecraft:white_wool_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]")
    st_se = BlockState.parse("minecraft:white_wool_stairs[facing=south,half=bottom,shape=outer_left,waterlogged=false]")
    for x in range(5):
        for z in range(5):
            y = min(x, z)
            g[x, y, z] = st_se if x == z else (st_s if z < x else st_e)
            s[x, y, z] = SLOT_ROOF_MAIN
            if y > 0:
                g[x, y - 1, z] = POPLAR_PLANKS
                s[x, y - 1, z] = SLOT_WALL_MAIN
    modules.append(BaseModule(
        name="roof_corner",
        blocks=g,
        slots=s,
        sockets={
            "+X": "roof_e", "-X": "air", "+Z": "roof_eF", "-Z": "air",
            "+Y": "air", "-Y": "roof_corner_mount@0",
        },
        weight=1.35,
        tags=frozenset({"roof", "exterior"}),
    ))

    # 16. roof_ridge
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, POPLAR_PLANKS, SLOT_WALL_MAIN)
    _fill_floor(g, s, 1, GRAY_CONCRETE, SLOT_WALL_VAR)
    g[1:4, 2, 1:4] = POPLAR_SLAB_BOT
    g[2, 2, 2] = LANTERN_STAND
    modules.append(BaseModule(
        name="roof_ridge",
        blocks=g,
        slots=s,
        sockets={
            "+X": "roof_in", "-X": "roof_in", "+Z": "roof_in", "-Z": "roof_in",
            "+Y": "air", "-Y": "int_v",
        },
        weight=1.2,
        tags=frozenset({"roof"}),
    ))

    # 17. garden_mushroom
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, MOSS_BLOCK)
    g[1, 1:4, 1] = POPLAR_LOG_Y
    g[1, 3:5, 0:3] = RED_LEAVES
    g[0:3, 3:5, 1] = RED_LEAVES
    g[1, 2, 0] = SHELF_MUSHROOM_N
    g[2, 2, 1] = SHELF_MUSHROOM_E
    g[3, 1, 3] = FLOWER_POT
    modules.append(BaseModule(
        name="garden_mushroom",
        blocks=g,
        slots=s,
        sockets={"+X": "garden", "-X": "garden", "+Z": "garden", "-Z": "garden", "+Y": "air", "-Y": "ground"},
        weight=0.9,
        tags=frozenset({"garden", "ground_only"}),
    ))

    # 18. garden_path
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, GRASS_BLOCK)
    g[1:4, 0, :] = STONE_BRICKS
    s[1:4, 0, :] = SLOT_FOUNDATION
    g[0, 1, 0:5] = OAK_FENCE_EW
    g[4, 1, 2] = POPLAR_LOG_Y
    g[4, 2, 2] = LANTERN_STAND
    modules.append(BaseModule(
        name="garden_path",
        blocks=g,
        slots=s,
        sockets={"+X": "garden", "-X": "garden", "+Z": "garden", "-Z": "garden", "+Y": "air", "-Y": "ground"},
        weight=0.85,
        tags=frozenset({"garden", "ground_only"}),
    ))

    # 19. balcony_copper
    g, s = _empty_grid(), _empty_slots()
    _fill_floor(g, s, 0, COPPER_GRATE, SLOT_WINDOW)
    g[:, 1, 0] = COPPER_GRATE
    s[:, 1, 0] = SLOT_WINDOW
    g[0, 1:4, 0] = TUFF_CHISELED
    s[0, 1:4, 0] = SLOT_ACCENT
    g[4, 1:4, 0] = TUFF_CHISELED
    s[4, 1:4, 0] = SLOT_ACCENT
    g[0, 4, 0] = LANTERN_HANG
    g[4, 4, 0] = LANTERN_HANG
    g[:, 0, 4] = POPLAR_PLANKS
    s[:, 0, 4] = SLOT_WALL_MAIN
    modules.append(BaseModule(
        name="balcony_copper",
        blocks=g,
        slots=s,
        sockets={
            "+X": "wall_e", "-X": "wall_eF", "+Z": "int", "-Z": "air",
            "+Y": "air", "-Y": "roof_mount@0",
        },
        weight=0.9,
        tags=frozenset({"exterior", "roof", "balcony"}),
    ))

    # 20. void_air
    g, s = _empty_grid(), _empty_slots()
    modules.append(BaseModule(
        name="void_air",
        blocks=g,
        slots=s,
        sockets={"+X": "air", "-X": "air", "+Z": "air", "-Z": "air", "+Y": "air", "-Y": "air"},
        weight=0.7,
        tags=frozenset({"void"}),
    ))

    return modules


BASE_MODULES: list[BaseModule] = _build_base_modules()


def build_variant_catalog() -> list[ModuleVariant]:
    """Expand all base modules across 0/90/180/270 rotations and deduplicate symmetries."""
    variants: list[ModuleVariant] = []
    seen_sigs: set[str] = set()
    action_id = 0

    for mod in BASE_MODULES:
        for rot in (0, 90, 180, 270):
            rot_blocks = rotate_module(mod.blocks, rot)
            rot_slots = _rotate_slots(mod.slots, rot)
            rot_socks = rotate_sockets(mod.sockets, rot)
            for st in rot_blocks.ravel():
                validate(st)
            validate_bed_pairs(rot_blocks)

            sock_sig = "|".join(f"{f}={rot_socks[f]}" for f in FACES)
            blk_sig = "|".join(st.to_string() for st in rot_blocks.ravel())
            digest = hashlib.sha256(f"{sock_sig}::{blk_sig}".encode("utf-8")).hexdigest()
            if digest in seen_sigs:
                continue
            seen_sigs.add(digest)
            variants.append(
                ModuleVariant(
                    action_id=action_id,
                    base_name=mod.name,
                    rotation=rot,
                    blocks=rot_blocks,
                    slots=rot_slots,
                    sockets=rot_socks,
                    weight=mod.weight,
                    tags=mod.tags,
                    signature=digest[:16],
                )
            )
            action_id += 1
    return variants


MODULE_VARIANTS: list[ModuleVariant] = build_variant_catalog()
N_ACTIONS: int = len(MODULE_VARIANTS)

_STAIR_BASE_MAP = {
    "minecraft:poplar_planks": "minecraft:poplar_stairs",
    "minecraft:white_wool": "minecraft:white_wool_stairs",
    "minecraft:gray_concrete": "minecraft:gray_concrete_stairs",
    "minecraft:quartz_bricks": "minecraft:quartz_stairs",
    "minecraft:chiseled_quartz_block": "minecraft:quartz_stairs",
    "minecraft:deepslate_bricks": "minecraft:deepslate_brick_stairs",
    "minecraft:deepslate_tiles": "minecraft:deepslate_brick_stairs",
    "minecraft:polished_blackstone_bricks": "minecraft:polished_blackstone_brick_stairs",
    "minecraft:spruce_planks": "minecraft:spruce_stairs",
    "minecraft:dark_oak_planks": "minecraft:dark_oak_stairs",
    "minecraft:prismarine_bricks": "minecraft:prismarine_brick_stairs",
}


def _coerce_stair_name(target_raw: str, fallback: str) -> str:
    base = target_raw.split("[", 1)[0]
    if base.endswith("_stairs") and base in BLOCK_CATALOG:
        return base
    if base in _STAIR_BASE_MAP and _STAIR_BASE_MAP[base] in BLOCK_CATALOG:
        return _STAIR_BASE_MAP[base]
    return fallback


def resolve_slot_state(slot_token: str | None, template_state: BlockState, palette: DynamicPalette) -> BlockState:
    """Resolve a module slot placeholder against a DynamicPalette preserving block properties."""
    if not slot_token or template_state == AIR:
        return template_state

    slot_map = {
        SLOT_FOUNDATION: palette.foundation,
        SLOT_WALL_MAIN: palette.wall_main,
        SLOT_WALL_VAR: palette.wall_variant,
        SLOT_ROOF_MAIN: palette.roof_main,
        SLOT_ROOF_TRIM: palette.roof_trim,
        SLOT_ACCENT: palette.accent,
        SLOT_WINDOW: palette.window,
    }
    target_raw = slot_map.get(slot_token)
    if not target_raw:
        return template_state

    target_base = target_raw.split("[", 1)[0]
    if template_state.name.endswith("_stairs"):
        stair_name = _coerce_stair_name(target_raw, template_state.name)
        props = {k: v for k, v in template_state.props if k in BLOCK_CATALOG[stair_name]}
        return BlockState(stair_name, tuple(props.items()))

    if target_base in BLOCK_CATALOG:
        allowed = BLOCK_CATALOG[target_base]
        preserved = tuple((k, v) for k, v in template_state.props if k in allowed)
        if not preserved and "waterlogged" in allowed and template_state.get("waterlogged"):
            preserved = (("waterlogged", template_state.get("waterlogged") or "false"),)
        # Ensure glass_pane / iron_bars keep directional connections
        if target_base in ("minecraft:glass_pane", "minecraft:iron_bars") and not preserved:
            preserved = (
                ("east", template_state.get("east", "true") or "true"),
                ("north", template_state.get("north", "false") or "false"),
                ("south", template_state.get("south", "false") or "false"),
                ("waterlogged", "false"),
                ("west", template_state.get("west", "true") or "true"),
            )
        candidate = BlockState(target_base, preserved)
        try:
            validate(candidate)
            return candidate
        except Exception:
            return template_state
    return template_state


def apply_palette_to_module(
    blocks: np.ndarray,
    slots: np.ndarray,
    palette: DynamicPalette,
    theme: str = "forest_manor",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Resolve slot placeholders across a 5x5x5 module with DynamicPalette and ruins weathering."""
    out = blocks.copy()
    w, h, length = out.shape
    for x in range(w):
        for y in range(h):
            for z in range(length):
                st: BlockState = out[x, y, z]
                if st == AIR:
                    continue
                slot_tok = slots[x, y, z]
                if slot_tok is not None:
                    out[x, y, z] = resolve_slot_state(slot_tok, st, palette)
                if "ruin" in theme and rng is not None:
                    cur: BlockState = out[x, y, z]
                    if cur.name in (
                        "minecraft:mossy_stone_bricks",
                        "minecraft:cracked_stone_bricks",
                        "minecraft:chiseled_tuff_bricks",
                    ):
                        roll = float(rng.random())
                        if roll < 0.12 and y > 0:
                            out[x, y, z] = AIR
                        elif roll < 0.22:
                            out[x, y, z] = MOSS_BLOCK if y == 0 else CRACKED_BRICKS
    return out


def apply_theme_to_blocks(
    blocks: np.ndarray,
    theme: str = "forest_manor",
    rng: np.random.Generator | None = None,
    palette: DynamicPalette | None = None,
    slots: np.ndarray | None = None,
) -> np.ndarray:
    """Compatibility helper mapping legacy theme names or DynamicPalette onto module blocks."""
    resolved = palette or resolve_palette_for_theme(theme)
    if slots is not None:
        return apply_palette_to_module(blocks, slots, resolved, theme=theme, rng=rng)

    out = blocks.copy()
    w, h, length = out.shape
    legacy_slot_guess = {
        "minecraft:stone_bricks": SLOT_FOUNDATION,
        "minecraft:tuff_bricks": SLOT_FOUNDATION,
        "minecraft:poplar_planks": SLOT_WALL_MAIN,
        "minecraft:white_wool": SLOT_WALL_VAR,
        "minecraft:white_wool_stairs": SLOT_ROOF_MAIN,
        "minecraft:poplar_stairs": SLOT_ROOF_TRIM,
        "minecraft:chiseled_tuff_bricks": SLOT_ACCENT,
        "minecraft:glass_pane": SLOT_WINDOW,
    }
    for x in range(w):
        for y in range(h):
            for z in range(length):
                st: BlockState = out[x, y, z]
                if st == AIR:
                    continue
                tok = legacy_slot_guess.get(st.name)
                if tok is not None:
                    out[x, y, z] = resolve_slot_state(tok, st, resolved)
                if "ruin" in theme and rng is not None:
                    cur: BlockState = out[x, y, z]
                    if cur.name in ("minecraft:mossy_stone_bricks", "minecraft:cracked_stone_bricks"):
                        roll = float(rng.random())
                        if roll < 0.12 and y > 0:
                            out[x, y, z] = AIR
                        elif roll < 0.22:
                            out[x, y, z] = MOSS_BLOCK if y == 0 else CRACKED_BRICKS
    return out


def _noise_hash3d(x: int, y: int, z: int, seed: int) -> float:
    """Deterministic 3D spatial hash in [0, 1] for texture gradient blending."""
    h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ (seed * 2654435761)
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    return (h % 10000) / 10000.0


class ArchitecturalDetailer:
    """Master Builder post-processing pass: 3D vertical gradient, roof eaves, and window sill depth."""

    @classmethod
    def apply(
        cls,
        blocks_3d: np.ndarray,
        palette: DynamicPalette,
        seed: int = 42,
        theme: str = "forest_manor",
    ) -> np.ndarray:
        """Apply deterministic craftsmanship detailing without breaking doors/beds/stairs/lights."""
        out = blocks_3d.copy()
        w, h, length = out.shape

        foundation_st = BlockState.parse(palette.foundation)
        wall_main_st = BlockState.parse(palette.wall_main)
        wall_var_st = BlockState.parse(palette.wall_variant)
        accent_st = BlockState.parse(palette.accent)
        roof_trim_stair_name = _coerce_stair_name(palette.roof_trim, "minecraft:poplar_stairs")

        # Choose matching wood trapdoor for window sills
        trapdoor_name = "minecraft:poplar_trapdoor"
        if "spruce" in palette.wall_main or "spruce" in palette.roof_trim:
            trapdoor_name = "minecraft:spruce_trapdoor"
        elif "dark_oak" in palette.wall_main or "dark_oak" in palette.roof_trim:
            trapdoor_name = "minecraft:dark_oak_trapdoor"

        protected_prefixes = (
            "minecraft:air",
            "minecraft:straw_bed",
            "minecraft:lantern",
            "minecraft:soul_lantern",
            "minecraft:campfire",
            "minecraft:bookshelf",
            "minecraft:flower_pot",
            "minecraft:shelf_mushroom",
        )

        # 1. Vertical block weight gradient + deterministic 3D noise texture blend
        for x in range(w):
            for y in range(h):
                for z in range(length):
                    st: BlockState = out[x, y, z]
                    if st.name in protected_prefixes or st.name.endswith(("_door", "_stairs", "_slab", "_trapdoor")):
                        continue
                    n = _noise_hash3d(x, y, z, seed)
                    height_norm = y / float(max(1, h - 1))
                    # Anchor lower skirt y <= 2 with foundation blocks
                    if st.name == wall_main_st.name and y <= 1 and n < 0.65:
                        out[x, y, z] = foundation_st
                    # Blend ~22% wall_variant into vertical main wall bands using 3D noise
                    elif st.name == wall_main_st.name and y >= 2 and height_norm < 0.85:
                        if 0.68 <= n < 0.90:
                            out[x, y, z] = wall_var_st
                        elif n >= 0.95 and (x + z) % 2 == 0:
                            out[x, y, z] = accent_st
                    # Occasional accent trim along mid-floor transitions
                    elif st.name == foundation_st.name and y > 2 and n < 0.14 and "ruin" not in theme:
                        out[x, y, z] = wall_var_st

        # 2. Window sill / trapdoor facade relief under exterior windows
        for x in range(1, w - 1):
            for y in range(2, h - 1):
                for z in range(1, length - 1):
                    st: BlockState = out[x, y, z]
                    if st.name not in ("minecraft:glass_pane", "minecraft:copper_grate", "minecraft:iron_bars"):
                        continue
                    for facing, (dx, dz) in (("north", (0, -1)), ("south", (0, 1)), ("west", (-1, 0)), ("east", (1, 0))):
                        ox, oz = x + dx, z + dz
                        if out[ox, y, oz] == AIR and out[ox, y - 1, oz] == AIR:
                            # Attach outward sill trapdoor against wall below window
                            out[ox, y - 1, oz] = BlockState.parse(
                                f"{trapdoor_name}[facing={facing},half=top,open=false,powered=false,waterlogged=false]"
                            )
                            break

        # 3. Roof eave overhang (project 1-block trim stair/eave outside outer upper roof stairs)
        eave_candidates: list[tuple[int, int, int, BlockState]] = []
        for x in range(w):
            for y in range(max(3, h - 5), h):
                for z in range(length):
                    st: BlockState = out[x, y, z]
                    if not st.name.endswith("_stairs") or st.get("half") != "bottom":
                        continue
                    facing = st.get("facing")
                    # Stair rises toward `facing`, so exterior lower edge is opposite `facing`
                    opp_delta = {
                        "south": (0, -1, "south"),
                        "north": (0, 1, "north"),
                        "east": (-1, 0, "east"),
                        "west": (1, 0, "west"),
                    }.get(facing or "")
                    if not opp_delta:
                        continue
                    dx, dz, stair_f = opp_delta
                    nx, nz = x + dx, z + dz
                    if 0 <= nx < w and 0 <= nz < length and out[nx, y, nz] == AIR:
                        eave_st = BlockState.parse(
                            f"{roof_trim_stair_name}[facing={stair_f},half=top,shape=straight,waterlogged=false]"
                        )
                        eave_candidates.append((nx, y, nz, eave_st))

        for ex, ey, ez, est in eave_candidates:
            if out[ex, ey, ez] == AIR:
                out[ex, ey, ez] = est

        return out
