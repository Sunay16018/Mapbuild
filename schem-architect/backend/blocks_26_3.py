"""Minecraft Java Edition 26.3 ("Wilderness Bound") block catalog, validation, and 3D rotation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

logger = logging.getLogger(__name__)


class BlockValidationError(ValueError):
    """Raised when a block ID, property, value, or bed pair is invalid."""


_DIRECTIONS = ("north", "east", "south", "west")
_STAIRS_SHAPES = ("straight", "inner_left", "inner_right", "outer_left", "outer_right")
_BOOL_VALS = ("true", "false")
_AXES = ("x", "y", "z")
_HALVES_TB = ("top", "bottom")
_HALVES_UL = ("upper", "lower")
_HINGES = ("left", "right")
_SLAB_TYPES = ("top", "bottom", "double")
_BED_PARTS = ("head", "foot")
_DISTANCES = tuple(str(i) for i in range(1, 8))

_STAIRS_PROPS: dict[str, frozenset[str]] = {
    "facing": frozenset(_DIRECTIONS),
    "half": frozenset(_HALVES_TB),
    "shape": frozenset(_STAIRS_SHAPES),
    "waterlogged": frozenset(_BOOL_VALS),
}

_CONNECTABLE_PROPS: dict[str, frozenset[str]] = {
    "north": frozenset(_BOOL_VALS),
    "east": frozenset(_BOOL_VALS),
    "south": frozenset(_BOOL_VALS),
    "west": frozenset(_BOOL_VALS),
    "waterlogged": frozenset(_BOOL_VALS),
}


def _norm_name(name: str) -> str:
    cleaned = name.strip().lower()
    if not cleaned:
        raise BlockValidationError("Block name cannot be empty.")
    return cleaned if ":" in cleaned else f"minecraft:{cleaned}"


@dataclass(frozen=True)
class BlockState:
    """Immutable, deterministically serialized Minecraft block state."""

    name: str
    props: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        normed_name = _norm_name(self.name)
        seen: dict[str, str] = {}
        for k, v in self.props:
            kk = str(k).strip().lower()
            vv = str(v).strip().lower()
            if not kk or not vv:
                raise BlockValidationError(f"Empty property key/value in {normed_name}")
            seen[kk] = vv
        sorted_props = tuple(sorted(seen.items(), key=lambda item: item[0]))
        object.__setattr__(self, "name", normed_name)
        object.__setattr__(self, "props", sorted_props)

    @classmethod
    def parse(cls, raw: str) -> BlockState:
        """Parse 'namespace:block[k=v,...]' into a BlockState."""
        text = raw.strip()
        if not text:
            raise BlockValidationError("Cannot parse empty block state string.")
        if "[" not in text:
            return cls(name=text, props=())
        if not text.endswith("]"):
            raise BlockValidationError(f"Malformed block state syntax: {raw!r}")
        idx = text.index("[")
        name_part = text[:idx]
        props_part = text[idx + 1 : -1].strip()
        if not props_part:
            return cls(name=name_part, props=())
        parsed_props: list[tuple[str, str]] = []
        for token in props_part.split(","):
            if "=" not in token:
                raise BlockValidationError(f"Malformed property {token!r} in {raw!r}")
            k, v = token.split("=", 1)
            parsed_props.append((k, v))
        return cls(name=name_part, props=tuple(parsed_props))

    def to_string(self) -> str:
        """Return deterministic canonical string representation."""
        if not self.props:
            return self.name
        joined = ",".join(f"{k}={v}" for k, v in self.props)
        return f"{self.name}[{joined}]"

    def prop_dict(self) -> dict[str, str]:
        return dict(self.props)

    def get(self, key: str, default: str | None = None) -> str | None:
        for k, v in self.props:
            if k == key:
                return v
        return default

    def with_props(self, **kw: str) -> BlockState:
        """Return a copy with updated properties."""
        merged = dict(self.props)
        for k, v in kw.items():
            merged[k.strip().lower()] = str(v).strip().lower()
        return BlockState(name=self.name, props=tuple(merged.items()))


# ASSUMPTION: Minecraft 26.3 ("Wilderness Bound") new blocks (poplar_* set, white_wool_stairs,
# gray_concrete_stairs, red_poplar_leaves, shelf_mushroom, straw_bed) follow standard Mojang
# block state schemas until cross-verified against a server.jar --reports blocks.json file.
BLOCK_CATALOG: dict[str, dict[str, frozenset[str]]] = {
    "minecraft:air": {},
    "minecraft:poplar_log": {"axis": frozenset(_AXES)},
    "minecraft:stripped_poplar_log": {"axis": frozenset(_AXES)},
    "minecraft:poplar_planks": {},
    "minecraft:poplar_stairs": dict(_STAIRS_PROPS),
    "minecraft:poplar_slab": {
        "type": frozenset(_SLAB_TYPES),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:poplar_trapdoor": {
        "facing": frozenset(_DIRECTIONS),
        "half": frozenset(_HALVES_TB),
        "open": frozenset(_BOOL_VALS),
        "powered": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:poplar_door": {
        "facing": frozenset(_DIRECTIONS),
        "half": frozenset(_HALVES_UL),
        "hinge": frozenset(_HINGES),
        "open": frozenset(_BOOL_VALS),
        "powered": frozenset(_BOOL_VALS),
    },
    "minecraft:white_wool_stairs": dict(_STAIRS_PROPS),
    "minecraft:gray_concrete_stairs": dict(_STAIRS_PROPS),
    "minecraft:red_poplar_leaves": {
        "distance": frozenset(_DISTANCES),
        "persistent": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    # ASSUMPTION: shelf_mushroom uses horizontal facing (north/east/south/west).
    # Must be cross-verified via load_vanilla_report() against 26.3 blocks.json.
    "minecraft:shelf_mushroom": {"facing": frozenset(_DIRECTIONS)},
    # ASSUMPTION: straw_bed uses standard bed properties facing, part, occupied.
    "minecraft:straw_bed": {
        "facing": frozenset(_DIRECTIONS),
        "part": frozenset(_BED_PARTS),
        "occupied": frozenset(_BOOL_VALS),
    },
    "minecraft:copper_grate": {"waterlogged": frozenset(_BOOL_VALS)},
    "minecraft:chiseled_tuff_bricks": {},
    "minecraft:tuff_bricks": {},
    "minecraft:lantern": {
        "hanging": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:glass_pane": dict(_CONNECTABLE_PROPS),
    "minecraft:oak_fence": dict(_CONNECTABLE_PROPS),
    "minecraft:stone_bricks": {},
    "minecraft:mossy_stone_bricks": {},
    "minecraft:cracked_stone_bricks": {},
    "minecraft:cobblestone": {},
    "minecraft:bookshelf": {},
    "minecraft:campfire": {
        "facing": frozenset(_DIRECTIONS),
        "lit": frozenset(_BOOL_VALS),
        "signal_fire": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:moss_block": {},
    "minecraft:grass_block": {"snowy": frozenset(_BOOL_VALS)},
    "minecraft:dirt": {},
    "minecraft:copper_block": {},
    "minecraft:cut_copper": {},
    "minecraft:oxidized_copper": {},
    "minecraft:white_wool": {},
    "minecraft:gray_concrete": {},
    "minecraft:oak_planks": {},
    "minecraft:flower_pot": {},
    # Dynamic palette architectural blocks (26.3)
    "minecraft:packed_ice": {},
    "minecraft:blue_ice": {},
    "minecraft:snow_block": {},
    "minecraft:quartz_bricks": {},
    "minecraft:chiseled_quartz_block": {},
    "minecraft:quartz_stairs": dict(_STAIRS_PROPS),
    "minecraft:sea_lantern": {},
    "minecraft:polished_blackstone_bricks": {},
    "minecraft:cracked_polished_blackstone_bricks": {},
    "minecraft:polished_blackstone_brick_stairs": dict(_STAIRS_PROPS),
    "minecraft:deepslate_bricks": {},
    "minecraft:deepslate_tiles": {},
    "minecraft:deepslate_brick_stairs": dict(_STAIRS_PROPS),
    "minecraft:basalt": {"axis": frozenset(_AXES)},
    "minecraft:magma_block": {},
    "minecraft:crying_obsidian": {},
    "minecraft:obsidian": {},
    "minecraft:soul_lantern": {
        "hanging": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:spruce_log": {"axis": frozenset(_AXES)},
    "minecraft:spruce_planks": {},
    "minecraft:spruce_stairs": dict(_STAIRS_PROPS),
    "minecraft:spruce_trapdoor": {
        "facing": frozenset(_DIRECTIONS),
        "half": frozenset(_HALVES_TB),
        "open": frozenset(_BOOL_VALS),
        "powered": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:dark_oak_log": {"axis": frozenset(_AXES)},
    "minecraft:dark_oak_planks": {},
    "minecraft:dark_oak_stairs": dict(_STAIRS_PROPS),
    "minecraft:dark_oak_trapdoor": {
        "facing": frozenset(_DIRECTIONS),
        "half": frozenset(_HALVES_TB),
        "open": frozenset(_BOOL_VALS),
        "powered": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:flowering_azalea_leaves": {
        "distance": frozenset(_DISTANCES),
        "persistent": frozenset(_BOOL_VALS),
        "waterlogged": frozenset(_BOOL_VALS),
    },
    "minecraft:prismarine_bricks": {},
    "minecraft:dark_prismarine": {},
    "minecraft:prismarine_brick_stairs": dict(_STAIRS_PROPS),
    "minecraft:amethyst_block": {},
    "minecraft:glowstone": {},
    "minecraft:iron_bars": dict(_CONNECTABLE_PROPS),
}

_VERIFIED_VANILLA_BLOCKS: dict[str, dict[str, frozenset[str]]] | None = None


def validate(state: BlockState) -> None:
    """Validate a BlockState against the 26.3 catalog and special block rules."""
    if state.name not in BLOCK_CATALOG:
        raise BlockValidationError(f"Unknown block ID: {state.name}")
    allowed_props = BLOCK_CATALOG[state.name]
    prop_map = state.prop_dict()
    for key, val in prop_map.items():
        if key not in allowed_props:
            raise BlockValidationError(
                f"Property {key!r} is not allowed on {state.name}. Allowed: {sorted(allowed_props)}"
            )
        if val not in allowed_props[key]:
            raise BlockValidationError(
                f"Invalid value {val!r} for {state.name}[{key}]. Allowed: {sorted(allowed_props[key])}"
            )
    if state.name in ("minecraft:red_poplar_leaves", "minecraft:flowering_azalea_leaves"):
        if prop_map.get("persistent") != "true":
            raise BlockValidationError(
                f"{state.name} requires persistent=true to prevent decay."
            )
    if state.name == "minecraft:straw_bed":
        if "facing" not in prop_map or "part" not in prop_map:
            raise BlockValidationError("minecraft:straw_bed requires both 'facing' and 'part'.")


def load_vanilla_report(path: str | Path) -> dict[str, dict[str, frozenset[str]]]:
    """Load vanilla blocks.json report generated by server.jar --reports and cross-check catalog."""
    global _VERIFIED_VANILLA_BLOCKS
    report_path = Path(path)
    if not report_path.exists():
        raise FileNotFoundError(f"Vanilla blocks report not found: {report_path}")
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    verified: dict[str, dict[str, frozenset[str]]] = {}
    for block_id, payload in raw.items():
        props_spec: dict[str, frozenset[str]] = {}
        for p_name, p_vals in payload.get("properties", {}).items():
            props_spec[p_name] = frozenset(str(v).lower() for v in p_vals)
        verified[_norm_name(block_id)] = props_spec

    for block_id, catalog_props in BLOCK_CATALOG.items():
        if block_id not in verified:
            logger.warning("Catalog block %s missing from vanilla report %s", block_id, report_path)
            continue
        rep_props = verified[block_id]
        for k, vals in catalog_props.items():
            if k not in rep_props:
                logger.warning("Property %s on %s missing in vanilla report", k, block_id)
            elif not vals.issubset(rep_props[k]):
                logger.warning(
                    "Property values mismatch on %s[%s]: catalog=%s report=%s",
                    block_id,
                    k,
                    sorted(vals),
                    sorted(rep_props[k]),
                )
    _VERIFIED_VANILLA_BLOCKS = verified
    return verified


def clear_vanilla_report() -> None:
    """Reset loaded vanilla report cache (mainly for testing)."""
    global _VERIFIED_VANILLA_BLOCKS
    _VERIFIED_VANILLA_BLOCKS = None


def resolve_with_fallback(
    state: BlockState,
    fallback_block: BlockState = BlockState("minecraft:stone_bricks"),
) -> BlockState:
    """Return fallback_block with warning if a vanilla report is loaded and state is unverified."""
    validate(state)
    if _VERIFIED_VANILLA_BLOCKS is None:
        return state
    if state.name not in _VERIFIED_VANILLA_BLOCKS:
        logger.warning(
            "Block %s not present in vanilla report; substituting %s",
            state.name,
            fallback_block.to_string(),
        )
        return fallback_block
    rep_props = _VERIFIED_VANILLA_BLOCKS[state.name]
    for k, v in state.props:
        if k not in rep_props or v not in rep_props[k]:
            logger.warning(
                "Block state %s invalid per vanilla report; substituting %s",
                state.to_string(),
                fallback_block.to_string(),
            )
            return fallback_block
    return state


def _rotate_dir(direction: str, steps_cw: int) -> str:
    idx = _DIRECTIONS.index(direction)
    return _DIRECTIONS[(idx + steps_cw) % 4]


def rotate_state(state: BlockState, rot: int) -> BlockState:
    """Rotate a BlockState clockwise around Y (looking from above) by 0/90/180/270 deg."""
    if rot not in (0, 90, 180, 270):
        raise ValueError(f"Rotation must be 0, 90, 180, or 270; got {rot}")
    if rot == 0 or not state.props:
        return state
    steps = rot // 90
    props = state.prop_dict()

    if "facing" in props and props["facing"] in _DIRECTIONS:
        props["facing"] = _rotate_dir(props["facing"], steps)

    if "axis" in props and rot in (90, 270):
        if props["axis"] == "x":
            props["axis"] = "z"
        elif props["axis"] == "z":
            props["axis"] = "x"

    # Directional connections (e.g. glass_pane, oak_fence)
    if any(d in props for d in _DIRECTIONS):
        conn = {d: props.get(d) for d in _DIRECTIONS if d in props}
        for d, val in conn.items():
            if val is not None:
                props[_rotate_dir(d, steps)] = val

    return BlockState(name=state.name, props=tuple(props.items()))


def mirror_state(state: BlockState, axis: Literal["x", "z"]) -> BlockState:
    """Mirror a BlockState across the X (east<->west) or Z (north<->south) axis."""
    if axis not in ("x", "z"):
        raise ValueError(f"Mirror axis must be 'x' or 'z'; got {axis}")
    if not state.props:
        return state
    props = state.prop_dict()

    if "facing" in props:
        f = props["facing"]
        if axis == "x":
            if f == "east":
                props["facing"] = "west"
            elif f == "west":
                props["facing"] = "east"
        else:
            if f == "north":
                props["facing"] = "south"
            elif f == "south":
                props["facing"] = "north"

    if "hinge" in props:
        if props["hinge"] == "left":
            props["hinge"] = "right"
        elif props["hinge"] == "right":
            props["hinge"] = "left"

    if "shape" in props:
        shape_swap = {
            "inner_left": "inner_right",
            "inner_right": "inner_left",
            "outer_left": "outer_right",
            "outer_right": "outer_left",
        }
        if props["shape"] in shape_swap:
            props["shape"] = shape_swap[props["shape"]]

    if axis == "x" and ("east" in props or "west" in props):
        e_val = props.get("east")
        w_val = props.get("west")
        if e_val is not None and w_val is not None:
            props["east"], props["west"] = w_val, e_val
    elif axis == "z" and ("north" in props or "south" in props):
        n_val = props.get("north")
        s_val = props.get("south")
        if n_val is not None and s_val is not None:
            props["north"], props["south"] = s_val, n_val

    return BlockState(name=state.name, props=tuple(props.items()))


def rotate_coords(
    x: int,
    y: int,
    z: int,
    size: tuple[int, int, int],
    rot: int,
) -> tuple[int, int, int]:
    """Rotate voxel coordinates (x, y, z) inside bounding box (W, H, L) clockwise around Y."""
    w, _h, length = size
    if rot == 0:
        return (x, y, z)
    if rot == 90:
        return (length - 1 - z, y, x)
    if rot == 180:
        return (w - 1 - x, y, length - 1 - z)
    if rot == 270:
        return (z, y, w - 1 - x)
    raise ValueError(f"Rotation must be 0, 90, 180, or 270; got {rot}")


def rotated_size(size: tuple[int, int, int], rot: int) -> tuple[int, int, int]:
    """Return bounding box dimensions after Y-axis rotation."""
    w, h, length = size
    if rot in (0, 180):
        return (w, h, length)
    if rot in (90, 270):
        return (length, h, w)
    raise ValueError(f"Rotation must be 0, 90, 180, or 270; got {rot}")


_BED_HEAD_OFFSET: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}


def validate_bed_pairs(blocks3d: np.ndarray) -> None:
    """Ensure every straw_bed half has a matching partner with identical facing."""
    if blocks3d.ndim != 3:
        raise BlockValidationError("blocks3d must be a 3D array (W, H, L).")
    w, h, length = blocks3d.shape
    visited: set[tuple[int, int, int]] = set()
    for x in range(w):
        for y in range(h):
            for z in range(length):
                if (x, y, z) in visited:
                    continue
                st: BlockState = blocks3d[x, y, z]
                if st.name != "minecraft:straw_bed":
                    continue
                validate(st)
                facing = st.get("facing")
                part = st.get("part")
                assert facing is not None and part is not None
                dx, dz = _BED_HEAD_OFFSET[facing]
                if part == "foot":
                    px, pz = x + dx, z + dz
                    expected_partner_part = "head"
                else:
                    px, pz = x - dx, z - dz
                    expected_partner_part = "foot"
                if not (0 <= px < w and 0 <= pz < length):
                    raise BlockValidationError(
                        f"straw_bed {part} at {(x, y, z)} facing={facing} has no room for partner."
                    )
                partner: BlockState = blocks3d[px, y, pz]
                if partner.name != "minecraft:straw_bed":
                    raise BlockValidationError(
                        f"straw_bed {part} at {(x, y, z)} missing partner at {(px, y, pz)}."
                    )
                if partner.get("facing") != facing or partner.get("part") != expected_partner_part:
                    raise BlockValidationError(
                        f"straw_bed mismatch between {(x, y, z)} ({st.to_string()}) "
                        f"and {(px, y, pz)} ({partner.to_string()})."
                    )
                visited.add((x, y, z))
                visited.add((px, y, pz))


def rotate_module(blocks3d: np.ndarray, rot: int) -> np.ndarray:
    """Rotate a 3D NumPy array of BlockState objects clockwise by 0/90/180/270 around Y."""
    if blocks3d.ndim != 3:
        raise ValueError("blocks3d must have shape (W, H, L)")
    if rot not in (0, 90, 180, 270):
        raise ValueError(f"Rotation must be 0, 90, 180, or 270; got {rot}")
    validate_bed_pairs(blocks3d)
    if rot == 0:
        return blocks3d.copy()

    w, h, length = blocks3d.shape
    nw, nh, nl = rotated_size((w, h, length), rot)
    out = np.empty((nw, nh, nl), dtype=object)

    # Vectorized index transformation via numpy meshgrid
    xs, ys, zs = np.meshgrid(
        np.arange(w), np.arange(h), np.arange(length), indexing="ij"
    )
    if rot == 90:
        nxs, nys, nzs = length - 1 - zs, ys, xs
    elif rot == 180:
        nxs, nys, nzs = w - 1 - xs, ys, length - 1 - zs
    else:  # 270
        nxs, nys, nzs = zs, ys, w - 1 - xs

    # Cache rotated BlockState instances for speed
    cache: dict[BlockState, BlockState] = {}
    flat_src = blocks3d.ravel()
    flat_dst = np.empty(flat_src.size, dtype=object)
    for idx, st in enumerate(flat_src):
        rot_st = cache.get(st)
        if rot_st is None:
            rot_st = rotate_state(st, rot)
            cache[st] = rot_st
        flat_dst[idx] = rot_st

    out[nxs.ravel(), nys.ravel(), nzs.ravel()] = flat_dst
    validate_bed_pairs(out)
    return out


def iter_catalog_blocks() -> Iterable[str]:
    """Yield all block IDs registered in the 26.3 catalog."""
    return BLOCK_CATALOG.keys()
