"""Dynamic Art Director palette definitions, 2D functional zoning, and Blueprint schema."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .blocks_26_3 import BLOCK_CATALOG, BlockState, BlockValidationError

RoofType = Literal["gabled", "hipped", "flat_battlement", "spire"]
ZoneType = Literal["main_hall", "tower", "courtyard", "garden"]


def _sanitize_catalog_block(raw: str, fallback: str) -> str:
    """Normalize a block ID and fall back safely if it is outside the 26.3 catalog."""
    text = (raw or "").strip().lower()
    if not text:
        return fallback
    base = text.split("[", 1)[0]
    normed = base if ":" in base else f"minecraft:{base}"
    if normed not in BLOCK_CATALOG:
        return fallback
    if "[" in text:
        try:
            st = BlockState.parse(text)
            return st.to_string()
        except BlockValidationError:
            return normed
    return normed


class DynamicPalette(BaseModel):
    """Dynamic 7-slot architectural material palette chosen from blocks_26_3."""

    foundation: str = "minecraft:stone_bricks"
    wall_main: str = "minecraft:poplar_planks"
    wall_variant: str = "minecraft:white_wool"
    roof_main: str = "minecraft:white_wool_stairs"
    roof_trim: str = "minecraft:poplar_stairs"
    accent: str = "minecraft:chiseled_tuff_bricks"
    window: str = "minecraft:glass_pane"

    @model_validator(mode="after")
    def _validate_against_catalog(self) -> DynamicPalette:
        self.foundation = _sanitize_catalog_block(self.foundation, "minecraft:stone_bricks")
        self.wall_main = _sanitize_catalog_block(self.wall_main, "minecraft:poplar_planks")
        self.wall_variant = _sanitize_catalog_block(self.wall_variant, "minecraft:white_wool")
        self.roof_main = _sanitize_catalog_block(self.roof_main, "minecraft:white_wool_stairs")
        self.roof_trim = _sanitize_catalog_block(self.roof_trim, "minecraft:poplar_stairs")
        self.accent = _sanitize_catalog_block(self.accent, "minecraft:chiseled_tuff_bricks")
        self.window = _sanitize_catalog_block(self.window, "minecraft:glass_pane")
        return self


CONCEPT_PALETTES: dict[str, DynamicPalette] = {
    "forest_manor": DynamicPalette(
        foundation="minecraft:stone_bricks",
        wall_main="minecraft:poplar_planks",
        wall_variant="minecraft:white_wool",
        roof_main="minecraft:white_wool_stairs",
        roof_trim="minecraft:poplar_stairs",
        accent="minecraft:chiseled_tuff_bricks",
        window="minecraft:glass_pane",
    ),
    "copper_fortress": DynamicPalette(
        foundation="minecraft:tuff_bricks",
        wall_main="minecraft:cut_copper",
        wall_variant="minecraft:oxidized_copper",
        roof_main="minecraft:gray_concrete_stairs",
        roof_trim="minecraft:deepslate_brick_stairs",
        accent="minecraft:copper_block",
        window="minecraft:copper_grate",
    ),
    "ancient_ruins": DynamicPalette(
        foundation="minecraft:mossy_stone_bricks",
        wall_main="minecraft:cracked_stone_bricks",
        wall_variant="minecraft:mossy_stone_bricks",
        roof_main="minecraft:deepslate_brick_stairs",
        roof_trim="minecraft:poplar_stairs",
        accent="minecraft:chiseled_tuff_bricks",
        window="minecraft:iron_bars",
    ),
    "ice_temple": DynamicPalette(
        foundation="minecraft:blue_ice",
        wall_main="minecraft:packed_ice",
        wall_variant="minecraft:quartz_bricks",
        roof_main="minecraft:quartz_stairs",
        roof_trim="minecraft:prismarine_brick_stairs",
        accent="minecraft:sea_lantern",
        window="minecraft:glass_pane",
    ),
    "steampunk_tower": DynamicPalette(
        foundation="minecraft:deepslate_bricks",
        wall_main="minecraft:cut_copper",
        wall_variant="minecraft:spruce_planks",
        roof_main="minecraft:deepslate_brick_stairs",
        roof_trim="minecraft:spruce_stairs",
        accent="minecraft:copper_block",
        window="minecraft:copper_grate",
    ),
    "volcanic_fortress": DynamicPalette(
        foundation="minecraft:obsidian",
        wall_main="minecraft:polished_blackstone_bricks",
        wall_variant="minecraft:cracked_polished_blackstone_bricks",
        roof_main="minecraft:polished_blackstone_brick_stairs",
        roof_trim="minecraft:deepslate_brick_stairs",
        accent="minecraft:magma_block",
        window="minecraft:iron_bars",
    ),
    "elf_treehouse": DynamicPalette(
        foundation="minecraft:moss_block",
        wall_main="minecraft:spruce_planks",
        wall_variant="minecraft:poplar_planks",
        roof_main="minecraft:spruce_stairs",
        roof_trim="minecraft:poplar_stairs",
        accent="minecraft:amethyst_block",
        window="minecraft:glass_pane",
    ),
    "ocean_sanctuary": DynamicPalette(
        foundation="minecraft:dark_prismarine",
        wall_main="minecraft:prismarine_bricks",
        wall_variant="minecraft:quartz_bricks",
        roof_main="minecraft:prismarine_brick_stairs",
        roof_trim="minecraft:quartz_stairs",
        accent="minecraft:sea_lantern",
        window="minecraft:glass_pane",
    ),
}


def resolve_palette_for_theme(theme: str, custom_palette: DynamicPalette | None = None) -> DynamicPalette:
    """Return a validated DynamicPalette for any theme name or custom palette."""
    if custom_palette is not None:
        return custom_palette
    key = theme.strip().lower().replace(" ", "_").replace("-", "_")
    if key in CONCEPT_PALETTES:
        return CONCEPT_PALETTES[key].model_copy()
    if any(k in key for k in ("ice", "buz", "snow", "kar", "glacier", "frost")):
        return CONCEPT_PALETTES["ice_temple"].model_copy()
    if any(k in key for k in ("steam", "clock", "gear", "brass", "buhar", "mekanik")):
        return CONCEPT_PALETTES["steampunk_tower"].model_copy()
    if any(k in key for k in ("volcan", "lava", "obsidian", "nether", "volkan", "lav", "bazalt")):
        return CONCEPT_PALETTES["volcanic_fortress"].model_copy()
    if any(k in key for k in ("elf", "tree", "ağaç", "agac", "druid", "fairy")):
        return CONCEPT_PALETTES["elf_treehouse"].model_copy()
    if any(k in key for k in ("ocean", "sea", "deniz", "okyanus", "prismarine", "aquatic")):
        return CONCEPT_PALETTES["ocean_sanctuary"].model_copy()
    if any(k in key for k in ("copper", "bakır", "bakir", "fortress", "kale", "citadel")):
        return CONCEPT_PALETTES["copper_fortress"].model_copy()
    if any(k in key for k in ("ruin", "harabe", "antik", "ancient", "temple", "tapınak")):
        return CONCEPT_PALETTES["ancient_ruins"].model_copy()
    return CONCEPT_PALETTES["forest_manor"].model_copy()


def select_tower_columns(gx: int, gz: int, tower_count: int) -> set[tuple[int, int]]:
    """Select perimeter/corner (x, z) coordinates for tower modules."""
    count = max(0, min(int(tower_count), 6))
    if count == 0 or gx < 2 or gz < 2:
        return set()
    candidates = [
        (0, 0),
        (gx - 1, 0),
        (0, gz - 1),
        (gx - 1, gz - 1),
        (gx // 2, 0),
        (gx // 2, gz - 1),
    ]
    chosen: set[tuple[int, int]] = set()
    for c in candidates:
        if len(chosen) >= count:
            break
        chosen.add(c)
    return chosen


def build_zone_matrix(
    grid_size: tuple[int, int, int],
    tower_count: int = 1,
    garden_density: float = 0.35,
    requested_zones: list[list[str]] | None = None,
) -> list[list[ZoneType]]:
    """Produce a (gx, gz) 2D functional zone layout matrix: main_hall, tower, courtyard, garden."""
    gx, _gy, gz = grid_size
    valid_zones = {"main_hall", "tower", "courtyard", "garden"}
    tower_cols = select_tower_columns(gx, gz, tower_count)

    matrix: list[list[ZoneType]] = [["main_hall" for _ in range(gz)] for _ in range(gx)]

    if (
        requested_zones
        and len(requested_zones) == gx
        and all(isinstance(row, list) and len(row) == gz for row in requested_zones)
    ):
        for x in range(gx):
            for z in range(gz):
                raw_z = str(requested_zones[x][z]).strip().lower()
                if raw_z in valid_zones:
                    matrix[x][z] = raw_z  # type: ignore[assignment]
        for tx, tz in tower_cols:
            matrix[tx][tz] = "tower"
        return matrix

    for x in range(gx):
        for z in range(gz):
            if (x, z) in tower_cols:
                matrix[x][z] = "tower"
                continue
            is_front_edge = z == 0 and 0 < x < gx - 1
            is_corner_garden = (x in (0, gx - 1) or z == gz - 1) and gx >= 4 and gz >= 4
            if garden_density >= 0.55 and is_corner_garden and ((x + z) % 2 == 1):
                matrix[x][z] = "garden"
            elif garden_density >= 0.4 and is_front_edge and x == gx // 2 and gx >= 4:
                matrix[x][z] = "courtyard"
            else:
                matrix[x][z] = "main_hall"

    core_cells = sum(1 for x in range(gx) for z in range(gz) if matrix[x][z] == "main_hall")
    if core_cells == 0 and gx > 0 and gz > 0:
        matrix[gx // 2][gz // 2] = "main_hall"
    return matrix


class Blueprint(BaseModel):
    """Structured Minecraft architectural plan produced by the Groq Dynamic Art Director."""

    grid_size: tuple[int, int, int] = Field(default=(4, 3, 4))
    theme: str = Field(default="forest_manor")
    concept: str = Field(default="")
    tower_count: int = Field(default=1)
    garden_density: float = Field(default=0.35)
    roof_style: RoofType = "gabled"
    seed: int | None = None
    description: str = ""
    palette: DynamicPalette = Field(default_factory=DynamicPalette)
    zones: list[list[ZoneType]] = Field(default_factory=list)

    @field_validator("grid_size", mode="before")
    @classmethod
    def _clamp_grid(cls, v: object) -> tuple[int, int, int]:
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            return (4, 3, 4)
        x = max(1, min(8, int(v[0])))
        y = max(1, min(6, int(v[1])))
        z = max(1, min(6, int(v[2])))
        return (x, y, z)

    @field_validator("theme", mode="before")
    @classmethod
    def _normalize_theme(cls, v: object) -> str:
        raw = str(v or "forest_manor").strip().lower()
        slug = re.sub(r"[^a-z0-9_\-]+", "_", raw).strip("_")
        return slug[:48] or "forest_manor"

    @field_validator("tower_count", mode="before")
    @classmethod
    def _clamp_towers(cls, v: object) -> int:
        return max(0, min(6, int(v)))

    @field_validator("garden_density", mode="before")
    @classmethod
    def _clamp_garden(cls, v: object) -> float:
        return max(0.0, min(1.0, float(v)))

    @model_validator(mode="after")
    def _populate_palette_and_zones(self) -> Blueprint:
        default_pal = DynamicPalette()
        if self.palette == default_pal and self.theme != "forest_manor":
            self.palette = resolve_palette_for_theme(self.theme)
        if not self.concept:
            self.concept = self.theme.replace("_", " ").title()
        gx, _gy, gz = self.grid_size
        if (
            not self.zones
            or len(self.zones) != gx
            or any(len(row) != gz for row in self.zones)
        ):
            self.zones = build_zone_matrix(
                self.grid_size,
                tower_count=self.tower_count,
                garden_density=self.garden_density,
            )
        return self
