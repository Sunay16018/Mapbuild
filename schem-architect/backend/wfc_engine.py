"""Wave Function Collapse (WFC) engine with 2D functional zoning, AC-3 propagation, and Master Builder detailing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .blocks_26_3 import BlockState
from .blueprint_schema import DynamicPalette, build_zone_matrix, resolve_palette_for_theme, select_tower_columns
from .modules_library import (
    AIR,
    FACES,
    MODULE_VARIANTS,
    N_ACTIONS,
    OPPOSITE_FACE,
    ArchitecturalDetailer,
    apply_palette_to_module,
    sockets_compatible,
)

logger = logging.getLogger(__name__)

_NEIGHBOR_DELTAS = {
    "+X": (1, 0, 0),
    "-X": (-1, 0, 0),
    "+Y": (0, 1, 0),
    "-Y": (0, -1, 0),
    "+Z": (0, 0, 1),
    "-Z": (0, 0, -1),
}


def _build_compat_tables() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    compat = np.zeros((6, N_ACTIONS, N_ACTIONS), dtype=bool)
    for f_idx, face in enumerate(FACES):
        opp = OPPOSITE_FACE[face]
        for a in range(N_ACTIONS):
            sa = MODULE_VARIANTS[a].sockets[face]
            for b in range(N_ACTIONS):
                sb = MODULE_VARIANTS[b].sockets[opp]
                if sockets_compatible(sa, sb):
                    compat[f_idx, a, b] = True

    side_allowed = np.zeros(N_ACTIONS, dtype=bool)
    bottom_allowed = np.zeros(N_ACTIONS, dtype=bool)
    top_allowed = np.zeros(N_ACTIONS, dtype=bool)

    for v in MODULE_VARIANTS:
        if v.sockets["-Y"] in ("ground", "air", "tower_v") or v.sockets["-Y"].startswith(("wall_base@", "corner_base@")):
            bottom_allowed[v.action_id] = True
        if v.sockets["+Y"] in ("air", "int_v", "tower_v") or v.sockets["+Y"].startswith(("wall_top@", "corner_top@")):
            top_allowed[v.action_id] = True
        side_allowed[v.action_id] = True

    return compat, {
        "bottom": bottom_allowed,
        "top": top_allowed,
        "side": side_allowed,
    }


COMPAT_MATRIX, BOUNDARY_BASE_MASKS = _build_compat_tables()
BASE_WEIGHTS = np.array([v.weight for v in MODULE_VARIANTS], dtype=np.float64)

_SIDE_SAFE_SOCKETS = frozenset({"air", "garden", "roof_in"})


@dataclass
class BlueprintSpec:
    """Internal blueprint constraints passed to WFC and Linear RL."""

    grid_size: tuple[int, int, int] = (4, 3, 4)
    theme: str = "forest_manor"
    tower_count: int = 0
    garden_density: float = 0.3
    roof_style: str = "gabled"
    seed: int | None = None
    palette: DynamicPalette | None = None
    zones: list[list[str]] | None = None


class WFCFailureError(RuntimeError):
    """Raised if WFC fails to resolve after max restarts."""


class WFCSolver:
    """3D Wave Function Collapse solver over 5x5x5 modules with zone & RL policy guidance."""

    def __init__(self, spec: BlueprintSpec) -> None:
        self.spec = spec
        self.gx, self.gy, self.gz = spec.grid_size
        self.base_seed = spec.seed if spec.seed is not None else 42
        self.zones = spec.zones or build_zone_matrix(
            spec.grid_size,
            tower_count=spec.tower_count,
            garden_density=spec.garden_density,
        )
        self.tower_coords = self._select_tower_columns()
        self.cell_weights = self._compute_cell_weights()

    def _select_tower_columns(self) -> set[tuple[int, int]]:
        """Identify tower columns from 2D zones matrix or tower_count fallback."""
        cols: set[tuple[int, int]] = set()
        for x in range(min(self.gx, len(self.zones))):
            for z in range(min(self.gz, len(self.zones[x]))):
                if self.zones[x][z] == "tower":
                    cols.add((x, z))
        if cols:
            return cols
        return select_tower_columns(self.gx, self.gz, self.spec.tower_count)

    def _compute_cell_weights(self) -> np.ndarray:
        """Compute per-cell module selection weights honoring blueprint & zone layout."""
        weights = np.broadcast_to(BASE_WEIGHTS, (self.gx, self.gy, self.gz, N_ACTIONS)).copy()
        is_roof_layer = self.gy - 1

        for x in range(self.gx):
            for y in range(self.gy):
                for z in range(self.gz):
                    is_perim = x == 0 or x == self.gx - 1 or z == 0 or z == self.gz - 1
                    zone = self.zones[x][z] if x < len(self.zones) and z < len(self.zones[x]) else "main_hall"
                    for v in MODULE_VARIANTS:
                        aid = v.action_id
                        if "ground_only" in v.tags and y > 0:
                            weights[x, y, z, aid] *= 0.05

                        # Functional zone guidance
                        if zone == "garden":
                            if y == 0 and "garden" in v.tags:
                                weights[x, y, z, aid] *= 5.0
                            elif y > 0 and v.base_name == "void_air":
                                weights[x, y, z, aid] *= 6.0
                        elif zone == "courtyard":
                            if y == 0 and v.base_name in ("garden_path", "entrance_arch"):
                                weights[x, y, z, aid] *= 4.0
                            elif y > 0 and v.base_name == "void_air":
                                weights[x, y, z, aid] *= 3.0
                        else:
                            if "garden" in v.tags:
                                if y == 0 and is_perim:
                                    weights[x, y, z, aid] *= 0.2 + 2.4 * self.spec.garden_density
                                else:
                                    weights[x, y, z, aid] *= 0.05

                        if y == 0 and is_perim and v.base_name == "entrance_arch":
                            weights[x, y, z, aid] *= 3.2
                        if self.gy > 1 and not is_perim and v.base_name == "stair_core":
                            weights[x, y, z, aid] *= 2.2

                        if y == is_roof_layer and "roof" in v.tags:
                            if self.spec.roof_style == "gabled" and v.base_name in ("roof_sloped", "roof_ridge"):
                                weights[x, y, z, aid] *= 3.5
                            elif self.spec.roof_style == "hipped" and v.base_name in ("roof_sloped", "roof_corner"):
                                weights[x, y, z, aid] *= 3.5
                            elif self.spec.roof_style == "flat_battlement" and v.base_name in ("balcony_copper", "roof_ridge", "tower_crown"):
                                weights[x, y, z, aid] *= 3.5
                            elif self.spec.roof_style == "spire" and v.base_name in ("tower_crown", "roof_corner", "roof_sloped"):
                                weights[x, y, z, aid] *= 3.5

                        if (x, z) in self.tower_coords:
                            if y == self.gy - 1 and v.base_name == "tower_crown":
                                weights[x, y, z, aid] *= 25.0
                            elif y < self.gy - 1 and v.base_name == "tower_body":
                                weights[x, y, z, aid] *= 25.0
        return weights

    def _init_domain(self) -> np.ndarray:
        """Create initial boolean possibility tensor (gx, gy, gz, N_ACTIONS) with boundary rules."""
        domain = np.ones((self.gx, self.gy, self.gz, N_ACTIONS), dtype=bool)
        for x in range(self.gx):
            for y in range(self.gy):
                for z in range(self.gz):
                    if y == 0:
                        domain[x, y, z] &= BOUNDARY_BASE_MASKS["bottom"]
                    if y == self.gy - 1:
                        domain[x, y, z] &= BOUNDARY_BASE_MASKS["top"]
                    for v in MODULE_VARIANTS:
                        aid = v.action_id
                        if x == 0 and v.sockets["-X"] not in _SIDE_SAFE_SOCKETS:
                            domain[x, y, z, aid] = False
                        if x == self.gx - 1 and v.sockets["+X"] not in _SIDE_SAFE_SOCKETS:
                            domain[x, y, z, aid] = False
                        if z == 0 and v.sockets["-Z"] not in _SIDE_SAFE_SOCKETS:
                            domain[x, y, z, aid] = False
                        if z == self.gz - 1 and v.sockets["+Z"] not in _SIDE_SAFE_SOCKETS:
                            domain[x, y, z, aid] = False
                        if (x, z) in self.tower_coords:
                            if y == self.gy - 1:
                                if v.base_name != "tower_crown":
                                    domain[x, y, z, aid] = False
                            else:
                                if v.base_name != "tower_body":
                                    domain[x, y, z, aid] = False
                        if y == 0 and self.gy > 1 and "roof" in v.tags and "tower" not in v.tags:
                            domain[x, y, z, aid] = False
        return domain

    def _propagate(self, domain: np.ndarray, queue: list[tuple[int, int, int]]) -> bool:
        """AC-3 constraint propagation. Returns False on contradiction."""
        in_queue = set(queue)
        while queue:
            cx, cy, cz = queue.pop(0)
            in_queue.discard((cx, cy, cz))
            cur_mask = domain[cx, cy, cz]
            if not np.any(cur_mask):
                return False
            for f_idx, face in enumerate(FACES):
                dx, dy, dz = _NEIGHBOR_DELTAS[face]
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if not (0 <= nx < self.gx and 0 <= ny < self.gy and 0 <= nz < self.gz):
                    continue
                allowed_by_cur = np.any(COMPAT_MATRIX[f_idx, cur_mask, :], axis=0)
                old_nb = domain[nx, ny, nz]
                new_nb = old_nb & allowed_by_cur
                if not np.any(new_nb):
                    return False
                if not np.array_equal(new_nb, old_nb):
                    domain[nx, ny, nz] = new_nb
                    if (nx, ny, nz) not in in_queue:
                        queue.append((nx, ny, nz))
                        in_queue.add((nx, ny, nz))
        return True

    def _pick_min_entropy_cell(
        self,
        domain: np.ndarray,
        collapsed: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int, int, int] | None:
        """Return uncollapsed cell with lowest Shannon entropy (tie-broken by RNG)."""
        best_cell: tuple[int, int, int] | None = None
        best_score = float("inf")
        for x in range(self.gx):
            for y in range(self.gy):
                for z in range(self.gz):
                    if collapsed[x, y, z]:
                        continue
                    mask = domain[x, y, z]
                    cnt = int(np.sum(mask))
                    if cnt == 0:
                        return (x, y, z)
                    w = self.cell_weights[x, y, z, mask]
                    s = float(np.sum(w))
                    if s <= 0:
                        ent = float(cnt)
                    else:
                        p = w / s
                        ent = -float(np.sum(p * np.log(p + 1e-12)))
                    score = ent + float(rng.uniform(0.0, 1e-4))
                    if score < best_score:
                        best_score = score
                        best_cell = (x, y, z)
        return best_cell

    def solve(
        self,
        action_selector: Callable[
            [tuple[int, int, int], np.ndarray, np.ndarray, np.random.Generator], int
        ]
        | None = None,
        max_backtracks: int = 40,
        max_restarts: int = 8,
    ) -> tuple[np.ndarray, list[tuple[tuple[int, int, int], np.ndarray, int]]]:
        """Solve WFC grid deterministically."""
        for restart in range(max_restarts):
            rng = np.random.default_rng(self.base_seed + restart * 9973)
            domain = self._init_domain()
            all_cells = [
                (x, y, z)
                for x in range(self.gx)
                for y in range(self.gy)
                for z in range(self.gz)
            ]
            if not self._propagate(domain, all_cells):
                continue

            collapsed = np.zeros((self.gx, self.gy, self.gz), dtype=bool)
            chosen = np.full((self.gx, self.gy, self.gz), -1, dtype=np.int32)
            history: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int], np.ndarray, int]] = []
            trajectory: list[tuple[tuple[int, int, int], np.ndarray, int]] = []
            backtracks = 0

            while True:
                cell = self._pick_min_entropy_cell(domain, collapsed, rng)
                if cell is None:
                    return chosen, trajectory

                cx, cy, cz = cell
                mask = domain[cx, cy, cz].copy()
                if not np.any(mask):
                    if not history or backtracks >= max_backtracks:
                        break
                    backtracks += 1
                    prev_dom, prev_col, prev_cho, pcell, _p_tried, p_act = history.pop()
                    if trajectory:
                        trajectory.pop()
                    domain = prev_dom
                    collapsed = prev_col
                    chosen = prev_cho
                    domain[pcell][p_act] = False
                    if not self._propagate(domain, [pcell]):
                        continue
                    continue

                if action_selector is not None:
                    act = int(action_selector(cell, mask, domain, rng))
                    if not mask[act]:
                        raise WFCFailureError(f"Action selector picked invalid masked action {act}")
                else:
                    valid_ids = np.flatnonzero(mask)
                    w = self.cell_weights[cx, cy, cz, valid_ids]
                    w_sum = float(np.sum(w))
                    probs = (w / w_sum) if w_sum > 0 else np.full(len(valid_ids), 1.0 / len(valid_ids))
                    act = int(rng.choice(valid_ids, p=probs))

                history.append((domain.copy(), collapsed.copy(), chosen.copy(), cell, mask.copy(), act))

                domain[cx, cy, cz] = False
                domain[cx, cy, cz, act] = True
                collapsed[cx, cy, cz] = True
                chosen[cx, cy, cz] = act
                trajectory.append((cell, mask, act))

                if not self._propagate(domain, [cell]):
                    if not history or backtracks >= max_backtracks:
                        break
                    backtracks += 1
                    prev_dom, prev_col, prev_cho, pcell, _p_tried, p_act = history.pop()
                    if trajectory:
                        trajectory.pop()
                    domain = prev_dom
                    collapsed = prev_col
                    chosen = prev_cho
                    domain[pcell][p_act] = False
                    self._propagate(domain, [pcell])

        raise WFCFailureError(
            f"WFC failed to solve {self.spec.grid_size} after {max_restarts} restarts."
        )


def assemble_block_states(
    action_grid: np.ndarray,
    theme: str = "forest_manor",
    seed: int | None = None,
    palette: DynamicPalette | None = None,
    apply_detailer: bool = True,
) -> np.ndarray:
    """Expand a (gx, gy, gz) module grid into a (W, H, L) array of BlockState objects."""
    gx, gy, gz = action_grid.shape
    w, h, length = gx * 5, gy * 5, gz * 5
    rng = np.random.default_rng(seed if seed is not None else 42)
    resolved_pal = palette or resolve_palette_for_theme(theme)

    blocks_3d = np.full((w, h, length), AIR, dtype=object)
    for mx in range(gx):
        for my in range(gy):
            for mz in range(gz):
                aid = int(action_grid[mx, my, mz])
                variant = MODULE_VARIANTS[aid]
                mod_blocks = apply_palette_to_module(
                    variant.blocks,
                    variant.slots,
                    resolved_pal,
                    theme=theme,
                    rng=rng,
                )
                x0, y0, z0 = mx * 5, my * 5, mz * 5
                blocks_3d[x0 : x0 + 5, y0 : y0 + 5, z0 : z0 + 5] = mod_blocks

    if apply_detailer:
        blocks_3d = ArchitecturalDetailer.apply(
            blocks_3d,
            palette=resolved_pal,
            seed=seed if seed is not None else 42,
            theme=theme,
        )
    return blocks_3d


def assemble_voxels(
    action_grid: np.ndarray,
    theme: str = "forest_manor",
    seed: int | None = None,
    palette: DynamicPalette | None = None,
    apply_detailer: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Expand a (gx, gy, gz) module action grid into a (W, H, L) palette-indexed voxel grid."""
    blocks_3d = assemble_block_states(
        action_grid,
        theme=theme,
        seed=seed,
        palette=palette,
        apply_detailer=apply_detailer,
    )
    w, h, length = blocks_3d.shape
    palette_map: dict[str, int] = {"minecraft:air": 0}
    palette_list: list[str] = ["minecraft:air"]
    voxel_grid = np.zeros((w, h, length), dtype=np.int32)

    for x in range(w):
        for y in range(h):
            for z in range(length):
                st: BlockState = blocks_3d[x, y, z]
                if st == AIR:
                    continue
                s = st.to_string()
                idx = palette_map.get(s)
                if idx is None:
                    idx = len(palette_list)
                    palette_map[s] = idx
                    palette_list.append(s)
                voxel_grid[x, y, z] = idx
    return voxel_grid, palette_list
