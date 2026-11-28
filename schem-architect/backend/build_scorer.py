"""Pure mathematical & topological NumPy architectural scorer (zero LLM/AI calls)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .blocks_26_3 import BlockState
from .blueprint_schema import Blueprint, DynamicPalette


@dataclass
class ScoreReport:
    """Detailed 6-dimension architectural evaluation report (0-100 scale)."""

    total_score: float
    grade: str
    subscores: dict[str, float]
    defects: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": round(self.total_score, 2),
            "grade": self.grade,
            "subscores": {k: round(float(v), 2) for k, v in self.subscores.items()},
            "defects": list(self.defects),
            "stats": dict(self.stats),
        }


_NON_STRUCTURAL_EXACT = frozenset({
    "minecraft:air",
    "minecraft:cave_air",
    "minecraft:void_air",
})

_LIGHT_BLOCKS = frozenset({
    "minecraft:lantern",
    "minecraft:soul_lantern",
    "minecraft:campfire",
    "minecraft:sea_lantern",
    "minecraft:glowstone",
    "minecraft:magma_block",
})

_WINDOW_BLOCKS = frozenset({
    "minecraft:glass_pane",
    "minecraft:copper_grate",
    "minecraft:iron_bars",
})

_FOLIAGE_GARDEN_BLOCKS = frozenset({
    "minecraft:red_poplar_leaves",
    "minecraft:flowering_azalea_leaves",
    "minecraft:moss_block",
    "minecraft:grass_block",
    "minecraft:shelf_mushroom",
    "minecraft:flower_pot",
    "minecraft:oak_fence",
})

# Structural/visual heaviness scale [0.1 .. 1.0] for vertical weight gradient correlation
_HEAVINESS_EXACT: dict[str, float] = {
    "minecraft:obsidian": 1.0,
    "minecraft:crying_obsidian": 0.96,
    "minecraft:polished_blackstone_bricks": 0.92,
    "minecraft:cracked_polished_blackstone_bricks": 0.88,
    "minecraft:deepslate_bricks": 0.92,
    "minecraft:deepslate_tiles": 0.90,
    "minecraft:basalt": 0.88,
    "minecraft:stone_bricks": 0.86,
    "minecraft:mossy_stone_bricks": 0.84,
    "minecraft:cracked_stone_bricks": 0.80,
    "minecraft:cobblestone": 0.85,
    "minecraft:tuff_bricks": 0.86,
    "minecraft:chiseled_tuff_bricks": 0.84,
    "minecraft:dark_prismarine": 0.86,
    "minecraft:blue_ice": 0.84,
    "minecraft:packed_ice": 0.72,
    "minecraft:copper_block": 0.78,
    "minecraft:cut_copper": 0.74,
    "minecraft:oxidized_copper": 0.68,
    "minecraft:quartz_bricks": 0.64,
    "minecraft:chiseled_quartz_block": 0.66,
    "minecraft:prismarine_bricks": 0.70,
    "minecraft:poplar_log": 0.65,
    "minecraft:stripped_poplar_log": 0.60,
    "minecraft:spruce_log": 0.68,
    "minecraft:dark_oak_log": 0.72,
    "minecraft:poplar_planks": 0.45,
    "minecraft:spruce_planks": 0.48,
    "minecraft:dark_oak_planks": 0.50,
    "minecraft:oak_planks": 0.46,
    "minecraft:white_wool": 0.25,
    "minecraft:snow_block": 0.28,
    "minecraft:gray_concrete": 0.55,
    "minecraft:glass_pane": 0.20,
    "minecraft:copper_grate": 0.35,
    "minecraft:iron_bars": 0.38,
    "minecraft:red_poplar_leaves": 0.14,
    "minecraft:flowering_azalea_leaves": 0.14,
}


def _block_heaviness(name: str) -> float:
    if name in _HEAVINESS_EXACT:
        return _HEAVINESS_EXACT[name]
    if name.endswith("_stairs") or name.endswith("_slab"):
        return 0.30
    if name.endswith("_trapdoor") or name.endswith("_door"):
        return 0.25
    return 0.50


def _base_name(raw: Any) -> str:
    if isinstance(raw, BlockState):
        return raw.name
    text = str(raw).strip().lower()
    if not text:
        return "minecraft:air"
    head = text.split("[", 1)[0]
    return head if ":" in head else f"minecraft:{head}"


def _extract_names_3d(
    blocks: np.ndarray,
    palette: list[str] | None = None,
) -> np.ndarray:
    """Convert either (W, H, L) BlockState/str array or int32+palette into canonical base-name array."""
    if np.issubdtype(blocks.dtype, np.integer):
        if palette is None:
            raise ValueError("palette must be supplied when blocks is an integer index array.")
        base_lut = np.array([_base_name(p) for p in palette], dtype=object)
        return base_lut[blocks]
    w, h, length = blocks.shape
    out = np.empty((w, h, length), dtype=object)
    flat_in = blocks.ravel()
    flat_out = out.ravel()
    cache: dict[Any, str] = {}
    for i, cell in enumerate(flat_in):
        bn = cache.get(cell)
        if bn is None:
            bn = _base_name(cell)
            cache[cell] = bn
        flat_out[i] = bn
    return out


def _shannon_entropy_and_harmony(counts: np.ndarray) -> tuple[float, float]:
    """Return (normalized Shannon entropy, harmony score in [0, 1] peaking around 70/25/5 mix)."""
    total = int(np.sum(counts))
    active = counts[counts > 0]
    if total == 0 or len(active) <= 1:
        return 0.0, 0.15
    probs = np.sort(active / float(total))[::-1]
    ent = float(-np.sum(probs * np.log2(probs + 1e-12)))
    max_ent = float(np.log2(len(probs)))
    norm_ent = ent / max(max_ent, 1e-6)

    # Ideal target share: 0.70 main, 0.25 variant, 0.05 accent (or remaining shares)
    p1 = float(probs[0])
    p2 = float(probs[1]) if len(probs) > 1 else 0.0
    p3 = float(np.sum(probs[2:])) if len(probs) > 2 else 0.0
    ratio_err = abs(p1 - 0.70) + abs(p2 - 0.25) + abs(p3 - 0.05)
    ratio_fit = max(0.0, 1.0 - ratio_err * 0.9)

    # Penalize chaotic noise (>8 almost uniform block types) and flat monotone (p1 > 0.93)
    mono_penalty = max(0.0, (p1 - 0.90) * 4.0)
    noise_penalty = max(0.0, (norm_ent - 0.88) * 1.8) if len(probs) >= 6 else 0.0
    harmony = max(0.0, min(1.0, 0.65 * ratio_fit + 0.35 * (1.0 - abs(norm_ent - 0.62)) - mono_penalty - noise_penalty))
    return ent, harmony


class BuildScorer:
    """Pure mathematical & rule-based 6-dimension architectural scorer (0-100)."""

    def evaluate(
        self,
        blocks: np.ndarray,
        blueprint: Blueprint | Any | None = None,
        palette: list[str] | None = None,
        zones: list[list[str]] | None = None,
    ) -> ScoreReport:
        """Evaluate a 3D voxel structure across 6 independent architectural dimensions."""
        names = _extract_names_3d(blocks, palette=palette)
        w, h, length = names.shape
        solid = ~np.isin(names, list(_NON_STRUCTURAL_EXACT))
        solid_count = int(np.sum(solid))

        if solid_count == 0:
            return ScoreReport(
                total_score=0.0,
                grade="D",
                subscores={
                    "structural_static": 0.0,
                    "interior_accessibility": 0.0,
                    "facade_depth_silhouette": 0.0,
                    "gradient_harmony": 0.0,
                    "symmetry_proportion": 0.0,
                    "blueprint_adherence": 0.0,
                },
                defects=["Yapı tamamen boş (katı blok yok)."],
                stats={"solid_voxels": 0, "floating_blocks": 0, "reachable_ratio": 0.0},
            )

        defects: list[str] = []

        # Helper boolean masks
        is_stairs = np.vectorize(lambda s: s.endswith("_stairs"), otypes=[bool])(names)
        is_slab = np.vectorize(lambda s: s.endswith("_slab"), otypes=[bool])(names)
        is_door = np.vectorize(lambda s: s.endswith("_door"), otypes=[bool])(names)
        is_trapdoor = np.vectorize(lambda s: s.endswith("_trapdoor"), otypes=[bool])(names)
        is_roof_eave = is_stairs | is_slab
        is_window = np.isin(names, list(_WINDOW_BLOCKS))
        is_light = np.isin(names, list(_LIGHT_BLOCKS))
        is_garden = np.isin(names, list(_FOLIAGE_GARDEN_BLOCKS))
        is_decor_nonstructural = is_roof_eave | is_trapdoor | is_light | is_garden | (names == "minecraft:flower_pot")

        # ------------------------------------------------------------------
        # 1. YAPISAL STATİK VE YERÇEKİMİ BÜTÜNLÜĞÜ (25 Puan)
        # ------------------------------------------------------------------
        grounded = np.zeros((w, h, length), dtype=bool)
        q_struct: deque[tuple[int, int, int]] = deque()
        xs0, zs0 = np.nonzero(solid[:, 0, :])
        for x0, z0 in zip(xs0.tolist(), zs0.tolist()):
            grounded[x0, 0, z0] = True
            q_struct.append((x0, 0, z0))

        while q_struct:
            cx, cy, cz = q_struct.popleft()
            if cx + 1 < w and solid[cx + 1, cy, cz] and not grounded[cx + 1, cy, cz]:
                grounded[cx + 1, cy, cz] = True
                q_struct.append((cx + 1, cy, cz))
            if cx - 1 >= 0 and solid[cx - 1, cy, cz] and not grounded[cx - 1, cy, cz]:
                grounded[cx - 1, cy, cz] = True
                q_struct.append((cx - 1, cy, cz))
            if cy + 1 < h and solid[cx, cy + 1, cz] and not grounded[cx, cy + 1, cz]:
                grounded[cx, cy + 1, cz] = True
                q_struct.append((cx, cy + 1, cz))
            if cy - 1 >= 0 and solid[cx, cy - 1, cz] and not grounded[cx, cy - 1, cz]:
                grounded[cx, cy - 1, cz] = True
                q_struct.append((cx, cy - 1, cz))
            if cz + 1 < length and solid[cx, cy, cz + 1] and not grounded[cx, cy, cz + 1]:
                grounded[cx, cy, cz + 1] = True
                q_struct.append((cx, cy, cz + 1))
            if cz - 1 >= 0 and solid[cx, cy, cz - 1] and not grounded[cx, cy, cz - 1]:
                grounded[cx, cy, cz - 1] = True
                q_struct.append((cx, cy, cz - 1))

        grounded_count = int(np.sum(grounded))
        floating_blocks = solid_count - grounded_count
        grounded_ratio = grounded_count / float(solid_count)

        # Cantilever length check: horizontal BFS distance from a column-supported cell per Y-slice
        cantilever_violations = 0
        max_cantilever_span = 0
        for y in range(1, h):
            layer_struct = solid[:, y, :] & ~is_decor_nonstructural[:, y, :]
            if not np.any(layer_struct):
                continue
            supported = layer_struct & solid[:, y - 1, :]
            dist = np.full((w, length), 999, dtype=np.int32)
            q_cant: deque[tuple[int, int]] = deque()
            sx, sz = np.nonzero(supported)
            for px, pz in zip(sx.tolist(), sz.tolist()):
                dist[px, pz] = 0
                q_cant.append((px, pz))
            while q_cant:
                px, pz = q_cant.popleft()
                nd = dist[px, pz] + 1
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, nz = px + dx, pz + dz
                    if 0 <= nx < w and 0 <= nz < length and layer_struct[nx, nz] and nd < dist[nx, nz]:
                        dist[nx, nz] = nd
                        q_cant.append((nx, nz))
            unreached = layer_struct & (dist > 2)
            cnt_bad = int(np.sum(unreached))
            cantilever_violations += cnt_bad
            finite_dists = dist[layer_struct & (dist < 999)]
            if finite_dists.size > 0:
                max_cantilever_span = max(max_cantilever_span, int(np.max(finite_dists)))

        # Center of mass vs y=0 footprint center
        sx_all, _sy_all, sz_all = np.nonzero(solid)
        com_x = float(np.mean(sx_all))
        com_z = float(np.mean(sz_all))
        if xs0.size > 0:
            base_cx = float(np.mean(xs0))
            base_cz = float(np.mean(zs0))
            com_offset = float(np.hypot((com_x - base_cx) / max(w * 0.5, 1.0), (com_z - base_cz) / max(length * 0.5, 1.0)))
        else:
            com_offset = 1.0

        float_penalty = min(16.0, floating_blocks * 0.65 + (1.0 - grounded_ratio) * 16.0)
        cantilever_penalty = min(6.0, cantilever_violations * 0.08)
        com_score = 4.0 * max(0.0, 1.0 - com_offset * 1.4)
        base_static = 15.0 * grounded_ratio + 6.0 * max(0.0, 1.0 - cantilever_violations / max(solid_count * 0.15, 1.0)) + com_score
        structural_static = max(0.0, min(25.0, base_static - float_penalty * 0.5 - cantilever_penalty * 0.4))
        if grounded_count == 0:
            structural_static = 0.0

        if floating_blocks > 0:
            defects.append(f"Statik hata: Zemine (y=0) bağlı olmayan {floating_blocks} adet havada blok adacığı tespit edildi.")
        if cantilever_violations > 6:
            defects.append(f"Konsol uyarısı: 2 bloktan uzun desteksiz {cantilever_violations} çıkıntı blok bulundu.")
        if com_offset > 0.35:
            defects.append(f"Kütle dengesi: Ağırlık merkezi taban merkezinden %{round(com_offset * 100)} kaymış.")

        # ------------------------------------------------------------------
        # 2. İÇ MEKAN ERİŞİLEBİLİRLİĞİ VE AKIŞKANLIK (20 Puan)
        # ------------------------------------------------------------------
        # A voxel (x, y, z) is walkable air if y >= 1, below is solid floor, and (y, y+1) are passable
        passable = (~solid) | is_door
        walkable = np.zeros((w, h, length), dtype=bool)
        for y in range(1, h - 1):
            floor_support = solid[:, y - 1, :] & ~is_garden[:, y - 1, :]
            walkable[:, y, :] = floor_support & passable[:, y, :] & passable[:, y + 1, :]

        # Classify enclosed interior floor spaces vs open outdoor sky spaces:
        # Roof-covered or walled-perimeter walkable cells count as interior rooms
        has_roof_above = np.zeros((w, h, length), dtype=bool)
        for y in range(1, h - 1):
            has_roof_above[:, y, :] = np.any(solid[:, y + 1 :, :], axis=1)

        interior_walkable = walkable & has_roof_above
        interior_count = int(np.sum(interior_walkable))
        door_coords = list(zip(*np.nonzero(is_door)))

        # Also recognize open ground-level arch thresholds if placed on perimeter at y=1
        entry_seeds: list[tuple[int, int, int]] = []
        for dx, dy, dz in door_coords:
            if dy < h - 1 and (walkable[dx, dy, dz] or (dy >= 1 and walkable[dx, max(1, dy - 1), dz])):
                entry_seeds.append((dx, dy if walkable[dx, dy, dz] else max(1, dy - 1), dz))
            elif 1 <= dy < h - 1:
                entry_seeds.append((dx, dy, dz))

        # Check perimeter doorway arches (open air with floor under & frame over on exterior shell)
        if not entry_seeds:
            for x in range(w):
                for z in range(length):
                    if walkable[x, 1, z] and (x in (0, w - 1) or z in (0, length - 1)):
                        if np.any(solid[x, 2:5, z]):
                            entry_seeds.append((x, 1, z))

        reachable = np.zeros((w, h, length), dtype=bool)
        q_acc: deque[tuple[int, int, int]] = deque()
        for sx, sy, sz in entry_seeds:
            if not reachable[sx, sy, sz]:
                reachable[sx, sy, sz] = True
                q_acc.append((sx, sy, sz))

        stair_links = 0
        # 3D BFS through 2-block headroom corridors + stair steps (dy in {-1, 0, +1})
        while q_acc:
            cx, cy, cz = q_acc.popleft()
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = cx + dx, cz + dz
                if not (0 <= nx < w and 0 <= nz < length):
                    continue
                for dy in (0, 1, -1):
                    ny = cy + dy
                    if not (1 <= ny < h - 1):
                        continue
                    if reachable[nx, ny, nz]:
                        continue
                    if walkable[nx, ny, nz] or (dy != 0 and is_roof_eave[nx, max(0, ny - 1), nz] and passable[nx, ny, nz]):
                        # Vertical transitions require stair/slab step or adjacent stair
                        if dy != 0:
                            step_ok = (
                                is_roof_eave[nx, max(0, ny - 1), nz]
                                or is_roof_eave[cx, max(0, cy - 1), cz]
                                or is_roof_eave[nx, ny, nz]
                                or is_roof_eave[cx, cy, cz]
                            )
                            if not step_ok:
                                continue
                            stair_links += 1
                        reachable[nx, ny, nz] = True
                        q_acc.append((nx, ny, nz))

        # Also check vertical stair columns connecting multi-story walkable planes (spiral stairs)
        if int(np.sum(is_stairs)) > 0 and entry_seeds:
            changed = True
            while changed:
                changed = False
                for x in range(w):
                    for z in range(length):
                        if not np.any(is_stairs[x, :, z]):
                            continue
                        # Find any reachable cell near this stair column
                        near_reach = False
                        for dx in (-2, -1, 0, 1, 2):
                            for dz in (-2, -1, 0, 1, 2):
                                ax, az = x + dx, z + dz
                                if 0 <= ax < w and 0 <= az < length and np.any(reachable[ax, :, az]):
                                    near_reach = True
                                    break
                            if near_reach:
                                break
                        if near_reach:
                            # Propagate along walkable cells adjacent to this stair column at higher floors
                            for sy in np.nonzero(is_stairs[x, :, z])[0].tolist():
                                for ay in range(max(1, sy - 1), min(h - 1, sy + 2)):
                                    for dx in (-1, 0, 1):
                                        for dz in (-1, 0, 1):
                                            ax, az = x + dx, z + dz
                                            if 0 <= ax < w and 0 <= az < length and walkable[ax, ay, az] and not reachable[ax, ay, az]:
                                                reachable[ax, ay, az] = True
                                                q_acc.append((ax, ay, az))
                                                stair_links += 1
                                                changed = True
                while q_acc:
                    cx, cy, cz = q_acc.popleft()
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, nz = cx + dx, cz + dz
                        if 0 <= nx < w and 0 <= nz < length and walkable[nx, cy, nz] and not reachable[nx, cy, nz]:
                            reachable[nx, cy, nz] = True
                            q_acc.append((nx, cy, nz))

        if interior_count == 0:
            reachable_ratio = 0.0
            interior_accessibility = 8.0 if int(np.sum(is_garden)) > solid_count * 0.25 else 2.0
            defects.append("İç mekan eksik: Yürünebilir kapalı yaşam alanı bulunamadı.")
        elif not door_coords and not entry_seeds:
            reachable_ratio = 0.0
            interior_accessibility = 0.0
            defects.append("Kritik erişim hatası: Dış giriş kapısı yok; iç mekan tamamen kilitli (dead-zone).")
        else:
            reached_int = int(np.sum(reachable & interior_walkable))
            reachable_ratio = reached_int / float(interior_count)
            multi_floor = h >= 10 and np.any(interior_walkable[:, 5:, :])
            stair_ok = (not multi_floor) or (int(np.sum(is_stairs)) >= 3 and stair_links > 0)
            stair_pts = 4.0 if stair_ok else (1.5 if int(np.sum(is_stairs)) > 0 else 0.0)
            door_pts = 3.0 if len(door_coords) > 0 else 1.5
            interior_accessibility = min(20.0, 13.0 * reachable_ratio + stair_pts + door_pts)
            if reachable_ratio < 0.7:
                defects.append(
                    f"Erişilebilirlik kusuru: Kapıdan başlayan koridorlar iç mekanın yalnızca %{round(reachable_ratio * 100)} kadarına ulaşıyor."
                )
            if multi_floor and not stair_ok:
                defects.append("Kat bağlantısı eksik: Üst katları bağlayan merdiven geçişi doğrulanamadı.")

        # ------------------------------------------------------------------
        # 3. DIŞ CEPHE DERİNLİĞİ VE SİLÜET KALİTESİ (20 Puan)
        # ------------------------------------------------------------------
        # Detect flat boxy >= 4x4 outer wall patches on X-faces and Z-faces without relief
        wall_relief_blocks = is_window | is_trapdoor | is_stairs | is_door | np.vectorize(
            lambda s: s.endswith("_log") or "chiseled" in s or "copper_block" in s, otypes=[bool]
        )(names)

        # Find outer bounding box of main structure on XZ
        col_has = np.any(solid & ~is_garden, axis=1)
        if np.any(col_has):
            cxs, czs = np.nonzero(col_has)
            min_x, max_x = int(np.min(cxs)), int(np.max(cxs))
            min_z, max_z = int(np.min(czs)), int(np.max(czs))
        else:
            min_x, max_x, min_z, max_z = 0, w - 1, 0, length - 1

        boxy_patches = 0
        total_facade_planes = 0

        # Check Z-facing facade slices (x, y) on outer boundaries & exposed walls
        for z_plane in (min_z, max_z):
            for x0 in range(max(0, min_x), max(min_x + 1, max_x - 2)):
                for y0 in range(0, max(1, h - 3)):
                    if x0 + 4 > w or y0 + 4 > h:
                        continue
                    patch_solid = solid[x0 : x0 + 4, y0 : y0 + 4, z_plane]
                    if int(np.sum(patch_solid)) < 14:
                        continue
                    total_facade_planes += 1
                    # Check if same block repeats flatly without recess/relief
                    patch_names = names[x0 : x0 + 4, y0 : y0 + 4, z_plane]
                    patch_relief = wall_relief_blocks[x0 : x0 + 4, y0 : y0 + 4, z_plane]
                    dz_out = -1 if z_plane == min_z else 1
                    nz_out = z_plane + dz_out
                    has_protrusion = (
                        0 <= nz_out < length and np.any(solid[x0 : x0 + 4, y0 : y0 + 4, nz_out])
                    )
                    unique_wall = len(set(patch_names[patch_solid].tolist()))
                    if unique_wall <= 1 and not np.any(patch_relief) and not has_protrusion:
                        boxy_patches += 1

        for x_plane in (min_x, max_x):
            for z0 in range(max(0, min_z), max(min_z + 1, max_z - 2)):
                for y0 in range(0, max(1, h - 3)):
                    if z0 + 4 > length or y0 + 4 > h:
                        continue
                    patch_solid = solid[x_plane, y0 : y0 + 4, z0 : z0 + 4]
                    if int(np.sum(patch_solid)) < 14:
                        continue
                    total_facade_planes += 1
                    patch_names = names[x_plane, y0 : y0 + 4, z0 : z0 + 4]
                    patch_relief = wall_relief_blocks[x_plane, y0 : y0 + 4, z0 : z0 + 4]
                    dx_out = -1 if x_plane == min_x else 1
                    nx_out = x_plane + dx_out
                    has_protrusion = (
                        0 <= nx_out < w and np.any(solid[nx_out, y0 : y0 + 4, z0 : z0 + 4])
                    )
                    unique_wall = len(set(patch_names[patch_solid].tolist()))
                    if unique_wall <= 1 and not np.any(patch_relief) and not has_protrusion:
                        boxy_patches += 1

        boxy_ratio = boxy_patches / float(max(1, total_facade_planes))
        relief_density = float(np.sum(wall_relief_blocks & solid)) / float(max(1, solid_count))
        facade_depth_pts = max(0.0, 10.0 * (1.0 - min(1.0, boxy_ratio * 1.4)) * min(1.0, 0.35 + relief_density * 4.5))

        # Roof & Eave overhang
        top_y_start = max(1, h - 5)
        top_slice_solid = solid[:, top_y_start:, :]
        top_solid_cnt = int(np.sum(top_slice_solid))
        top_sloped_cnt = int(np.sum(is_roof_eave[:, top_y_start:, :]))
        sloped_ratio = top_sloped_cnt / float(max(1, top_solid_cnt))

        # Check eave overhangs: upper roof/stair blocks extending past wall columns below
        eave_blocks = 0
        wall_base_footprint = np.any(solid[:, : max(1, top_y_start), :] & ~is_garden[:, : max(1, top_y_start), :], axis=1)
        upper_roof_mask = is_roof_eave[:, max(2, top_y_start - 1) :, :]
        for x in range(w):
            for z in range(length):
                if np.any(upper_roof_mask[x, :, z]) and not wall_base_footprint[x, z]:
                    eave_blocks += 1

        roof_pts = 6.5 * min(1.0, sloped_ratio / 0.28)
        eave_pts = 3.5 * min(1.0, eave_blocks / max(4.0, (w + length) * 0.45))
        facade_depth_silhouette = min(20.0, facade_depth_pts + roof_pts + eave_pts)

        if boxy_patches > 2:
            defects.append(f"Kutu bina kusuru: Girintisiz ve süslemesiz {boxy_patches} düz 4x4 duvar yüzeyi tespit edildi.")
        if sloped_ratio < 0.08:
            defects.append("Çatı formu düz: Üst katmanda eğimli merdiven/basamak çatı ve saçak eksik.")

        # ------------------------------------------------------------------
        # 4. BLOK GRADYANI VE DOKU HARMONİ SKORU (15 Puan)
        # ------------------------------------------------------------------
        # Focus on wall/structural surface blocks (exclude air, doors, beds, pots)
        palette_freq: dict[str, int] = {}
        y_vals: list[float] = []
        heavy_vals: list[float] = []
        unique_structural_names = names[solid & ~is_garden & ~is_light & ~is_door]
        for bn in unique_structural_names.tolist():
            palette_freq[bn] = palette_freq.get(bn, 0) + 1

        counts_arr = np.array(list(palette_freq.values()), dtype=np.float64)
        wall_entropy, harmony_fit = _shannon_entropy_and_harmony(counts_arr)

        # Vertical weight gradient: Pearson correlation between (1 - y/H) and block heaviness
        sx, sy, sz = np.nonzero(solid & ~is_garden & ~is_light)
        for vx, vy, vz in zip(sx.tolist(), sy.tolist(), sz.tolist()):
            y_vals.append(float(h - 1 - vy))
            heavy_vals.append(_block_heaviness(names[vx, vy, vz]))

        if len(y_vals) >= 10 and np.std(y_vals) > 1e-6 and np.std(heavy_vals) > 1e-6:
            corr = float(np.corrcoef(y_vals, heavy_vals)[0, 1])
            if np.isnan(corr):
                corr = 0.0
        else:
            corr = 0.0

        gradient_score = 6.0 * max(0.0, min(1.0, (corr + 0.15) / 0.55))
        harmony_score = 9.0 * harmony_fit
        gradient_harmony = min(15.0, harmony_score + gradient_score)

        if len(palette_freq) <= 1:
            defects.append("Doku monotonluğu: Yapı tek bir blok türüyle örülmüş, görsel çeşitlilik eksik.")
        if corr < 0.0:
            defects.append("Dikey ağırlık gradyanı ters: Ağır taş/temel bloklar alt kat yerine üstte yoğunlaşmış.")

        # ------------------------------------------------------------------
        # 5. MİMARİ SİMETRİ VE ORAN DENGESİ (10 Puan)
        # ------------------------------------------------------------------
        # Local mirror symmetry across X and Z around occupied bounding box
        occ_solid = solid[:, :, :]
        half_x = max(1, (max_x - min_x + 1) // 2)
        sym_m = 0
        sym_t = 0
        for y in range(h):
            for z in range(min_z, max_z + 1):
                for dx in range(half_x):
                    lx = min_x + dx
                    rx = max_x - dx
                    if lx >= rx:
                        continue
                    a = bool(occ_solid[lx, y, z])
                    b = bool(occ_solid[rx, y, z])
                    if a or b:
                        sym_t += 1
                        if a == b:
                            sym_m += 1
        sym_x = sym_m / float(max(1, sym_t))

        half_z = max(1, (max_z - min_z + 1) // 2)
        sym_mz = 0
        sym_tz = 0
        for y in range(h):
            for x in range(min_x, max_x + 1):
                for dz in range(half_z):
                    lz = min_z + dz
                    rz = max_z - dz
                    if lz >= rz:
                        continue
                    a = bool(occ_solid[x, y, lz])
                    b = bool(occ_solid[x, y, rz])
                    if a or b:
                        sym_tz += 1
                        if a == b:
                            sym_mz += 1
        sym_z = sym_mz / float(max(1, sym_tz))
        mirror_sym = max(sym_x, sym_z)

        # Peak symmetry score between 75% and 90% (organic architectural balance)
        if 0.72 <= mirror_sym <= 0.92:
            sym_pts = 5.0
        elif mirror_sym > 0.92:
            sym_pts = 4.35
        else:
            sym_pts = 5.0 * (mirror_sym / 0.72)

        win_count = int(np.sum(is_window))
        light_count = int(np.sum(is_light))
        expected_win = max(4.0, solid_count * 0.025)
        expected_lights = max(2.0, interior_count * 0.04)
        window_pts = 2.5 * min(1.0, win_count / expected_win)
        light_pts = 2.5 * min(1.0, light_count / expected_lights)
        symmetry_proportion = min(10.0, sym_pts + window_pts + light_pts)

        if light_count < 2 and interior_count > 10:
            defects.append("Aydınlatma eksik: İç mekanlarda karanlık kör noktalar oluşuyor.")

        # ------------------------------------------------------------------
        # 6. BLUEPRINT HEDEF UYUMU (10 Puan)
        # ------------------------------------------------------------------
        tower_target = int(getattr(blueprint, "tower_count", 0) or 0)
        garden_target = float(getattr(blueprint, "garden_density", 0.35) or 0.0)
        roof_style = str(getattr(blueprint, "roof_style", "gabled") or "gabled")
        bp_pal = getattr(blueprint, "palette", None)
        if not isinstance(bp_pal, DynamicPalette) and isinstance(bp_pal, dict):
            bp_pal = DynamicPalette.model_validate(bp_pal)

        # Tower silhouette detection: columns reaching >= 75% of max solid height
        col_heights = np.zeros((w, length), dtype=np.int32)
        for y in range(h):
            col_heights = np.where(solid[:, y, :] & ~is_garden[:, y, :], y + 1, col_heights)
        max_h_actual = int(np.max(col_heights))

        # Check tower zone occupancy if grid size known
        grid_size = tuple(getattr(blueprint, "grid_size", (max(1, w // 5), max(1, h // 5), max(1, length // 5))))
        gx, gy, gz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        bp_zones = zones or getattr(blueprint, "zones", None)

        tower_pts = 3.0
        if tower_target > 0:
            tall_cells = 0
            for mx in range(gx):
                for mz in range(gz):
                    sub = col_heights[mx * 5 : min(w, (mx + 1) * 5), mz * 5 : min(length, (mz + 1) * 5)]
                    if sub.size > 0 and int(np.max(sub)) >= max(5, max_h_actual - 2):
                        if bp_zones and mx < len(bp_zones) and mz < len(bp_zones[mx]) and bp_zones[mx][mz] == "tower":
                            tall_cells += 1
                        elif mx in (0, gx - 1) and mz in (0, gz - 1):
                            tall_cells += 1
            tower_pts = 3.0 * min(1.0, tall_cells / float(max(1, min(tower_target, 4))))

        garden_actual_ratio = int(np.sum(is_garden)) / float(max(1, w * length))
        garden_pts = 2.0 * max(0.0, 1.0 - abs(garden_actual_ratio - garden_target * 0.45) * 1.4)

        height_pts = 2.5 * min(1.0, max_h_actual / float(max(4, gy * 4)))
        if roof_style == "flat_battlement" and int(np.sum(is_slab | is_roof_eave)) > 0:
            height_pts = max(height_pts, 2.2)

        palette_pts = 2.5
        if bp_pal is not None:
            wanted = {
                _base_name(bp_pal.foundation),
                _base_name(bp_pal.wall_main),
                _base_name(bp_pal.wall_variant),
                _base_name(bp_pal.roof_main).replace("_stairs", ""),
                _base_name(bp_pal.accent),
            }
            present = {k.replace("_stairs", "") for k in palette_freq} | set(palette_freq.keys())
            matches = sum(1 for item in wanted if item in present)
            palette_pts = 2.5 * (matches / float(max(1, len(wanted))))

        blueprint_adherence = min(10.0, tower_pts + garden_pts + height_pts + palette_pts)

        # Total score clamped to [0, 100]
        total_score = max(
            0.0,
            min(
                100.0,
                structural_static
                + interior_accessibility
                + facade_depth_silhouette
                + gradient_harmony
                + symmetry_proportion
                + blueprint_adherence,
            ),
        )

        if total_score >= 90.0:
            grade = "S+"
        elif total_score >= 82.0:
            grade = "S"
        elif total_score >= 72.0:
            grade = "A"
        elif total_score >= 60.0:
            grade = "B"
        elif total_score >= 45.0:
            grade = "C"
        else:
            grade = "D"

        if not defects:
            defects.append("Mimari bütünlük, erişilebilirlik, cephe derinliği ve blok gradyanı dengeli.")

        return ScoreReport(
            total_score=round(total_score, 2),
            grade=grade,
            subscores={
                "structural_static": round(structural_static, 2),
                "interior_accessibility": round(interior_accessibility, 2),
                "facade_depth_silhouette": round(facade_depth_silhouette, 2),
                "gradient_harmony": round(gradient_harmony, 2),
                "symmetry_proportion": round(symmetry_proportion, 2),
                "blueprint_adherence": round(blueprint_adherence, 2),
            },
            defects=defects,
            stats={
                "solid_voxels": solid_count,
                "floating_blocks": floating_blocks,
                "grounded_ratio": round(grounded_ratio, 3),
                "cantilever_violations": cantilever_violations,
                "max_cantilever_span": max_cantilever_span,
                "com_offset": round(com_offset, 3),
                "interior_walkable_cells": interior_count,
                "reachable_ratio": round(reachable_ratio, 3),
                "boxy_patches": boxy_patches,
                "eave_overhang_blocks": eave_blocks,
                "wall_entropy": round(wall_entropy, 3),
                "vertical_gradient_corr": round(corr, 3),
                "mirror_symmetry": round(mirror_sym, 3),
                "palette_size": len(palette_freq),
                "light_sources": light_count,
                "window_blocks": win_count,
            },
        )
