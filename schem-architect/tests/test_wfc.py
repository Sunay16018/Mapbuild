"""Tests for module library, socket compatibility, WFC determinism, and constraints."""

from __future__ import annotations

import numpy as np

from backend.blocks_26_3 import validate, validate_bed_pairs
from backend.modules_library import (
    BASE_MODULES,
    FACES,
    MODULE_VARIANTS,
    N_ACTIONS,
    OPPOSITE_FACE,
    sockets_compatible,
)
from backend.wfc_engine import COMPAT_MATRIX, BlueprintSpec, WFCSolver, assemble_voxels


def test_modules_library_counts_and_validity() -> None:
    assert len(BASE_MODULES) >= 16
    assert N_ACTIONS >= 64
    for v in MODULE_VARIANTS:
        assert v.blocks.shape == (5, 5, 5)
        for st in v.blocks.ravel():
            validate(st)
        validate_bed_pairs(v.blocks)


def test_wfc_determinism_and_socket_consistency() -> None:
    spec = BlueprintSpec(
        grid_size=(4, 3, 4),
        theme="forest_manor",
        tower_count=2,
        garden_density=0.5,
        roof_style="gabled",
        seed=12345,
    )
    s1, _ = WFCSolver(spec).solve()
    s2, _ = WFCSolver(spec).solve()
    assert np.array_equal(s1, s2)

    gx, gy, gz = s1.shape
    deltas = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
    for x in range(gx):
        for y in range(gy):
            for z in range(gz):
                va = MODULE_VARIANTS[int(s1[x, y, z])]
                for face, (dx, dy, dz) in deltas.items():
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < gx and 0 <= ny < gy and 0 <= nz < gz:
                        vb = MODULE_VARIANTS[int(s1[nx, ny, nz])]
                        assert sockets_compatible(va.sockets[face], vb.sockets[OPPOSITE_FACE[face]])

    # Tower columns enforced
    assert MODULE_VARIANTS[int(s1[0, 0, 0])].base_name == "tower_body"
    assert MODULE_VARIANTS[int(s1[0, gy - 1, 0])].base_name == "tower_crown"


def test_wfc_never_picks_incompatible_neighbor_and_voxel_assembly() -> None:
    # Verify COMPAT_MATRIX blocks incompatible sockets during propagation
    spec = BlueprintSpec(grid_size=(3, 2, 3), theme="ancient_ruins", tower_count=0, garden_density=0.4, seed=77)
    solver = WFCSolver(spec)
    grid, traj = solver.solve()
    for _cell, mask, chosen_act in traj:
        assert mask[chosen_act]
    # Check an incompatible pair is False in COMPAT_MATRIX
    int_var = next(v for v in MODULE_VARIANTS if v.base_name == "interior_hall")
    void_var = next(v for v in MODULE_VARIANTS if v.base_name == "void_air")
    f_idx = FACES.index("+X")
    assert not COMPAT_MATRIX[f_idx, int_var.action_id, void_var.action_id]

    voxels, palette = assemble_voxels(grid, theme="ancient_ruins", seed=77)
    assert voxels.shape == (15, 10, 15)
    assert palette[0] == "minecraft:air"
