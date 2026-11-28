"""Tests for feature-based Linear Value RL, RLHF updates, DynamicPalette, and backup recovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.blueprint_schema import Blueprint, DynamicPalette, resolve_palette_for_theme
from backend.modules_library import MODULE_VARIANTS
from backend.rl_trainer import (
    FEATURE_DIM,
    DuplicateVoteError,
    RLTrainer,
    TrajectoryNotFoundError,
    evaluate_structure,
    extract_features,
)
from backend.wfc_engine import BlueprintSpec


def _variant_id(base_name: str) -> int:
    return next(v.action_id for v in MODULE_VARIANTS if v.base_name == base_name)


def test_feature_vector_shape_and_reward_scoring() -> None:
    spec = BlueprintSpec(grid_size=(3, 2, 3), theme="forest_manor", tower_count=0, seed=42)
    domain = np.ones((3, 2, 3, len(MODULE_VARIANTS)), dtype=bool)
    zones = [["main_hall"] * 3 for _ in range(3)]
    phi = extract_features((1, 0, 0), _variant_id("entrance_arch"), domain, 0, 18, spec, zones)
    assert phi.shape == (FEATURE_DIM,)
    assert phi[0] == 1.0
    assert phi[12] == 1.0

    # Good grounded structure vs floating structure
    good = np.full((3, 2, 3), _variant_id("void_air"), dtype=np.int32)
    good[1, 0, 0] = _variant_id("entrance_arch")
    good[1, 0, 1] = _variant_id("stair_core")
    good[1, 0, 2] = _variant_id("interior_hearth")
    good[1, 1, 1] = _variant_id("stair_core")
    good[1, 1, 2] = _variant_id("interior_bedroom")
    good[0, 1, 1] = _variant_id("roof_ridge")

    good_score, bd_good = evaluate_structure(good, spec)
    assert good_score > 40.0
    assert "structural_static" in bd_good

    bad = np.full((3, 2, 3), _variant_id("void_air"), dtype=np.int32)
    bad[1, 1, 1] = _variant_id("interior_library")
    bad_score, bd_bad = evaluate_structure(bad, spec)
    assert bad_score < good_score
    assert bd_bad["structural_static"] < 5.0


def test_rlhf_updates_linear_weights_and_rejects_duplicates(tmp_path: Path) -> None:
    trainer = RLTrainer(data_dir=tmp_path)
    spec = BlueprintSpec(grid_size=(3, 2, 3), theme="copper_fortress", tower_count=1, seed=9)
    _grid, report = trainer.generate_with_policy(spec, build_id="b_pos")
    assert 0.0 <= report.total_score <= 100.0
    w_before = trainer.weights.copy()

    trainer.apply_feedback("b_pos", 50.0)
    assert not np.allclose(trainer.weights, w_before)

    with pytest.raises(DuplicateVoteError):
        trainer.apply_feedback("b_pos", 50.0)

    with pytest.raises(TrajectoryNotFoundError):
        trainer.apply_feedback("missing_id", -50.0)

    _grid2, _ = trainer.generate_with_policy(spec, build_id="b_neg")
    w_mid = trainer.weights.copy()
    trainer.apply_feedback("b_neg", -50.0)
    assert not np.allclose(trainer.weights, w_mid)


def test_dynamic_art_director_concepts_and_zones() -> None:
    bp = Blueprint(grid_size=(20, 0, 99), tower_count=12, garden_density=2.5)
    assert bp.grid_size == (8, 1, 6)
    assert bp.tower_count == 6
    assert bp.garden_density == 1.0
    assert len(bp.zones) == 8
    assert len(bp.zones[0]) == 6

    bp1 = Blueprint(
        grid_size=(4, 3, 4),
        theme="ice_temple",
        concept="Buz Tapınağı",
        tower_count=2,
        roof_style="spire",
    )
    assert bp1.theme == "ice_temple"
    assert bp1.palette.foundation == "minecraft:blue_ice"
    assert bp1.tower_count == 2
    assert bp1.roof_style == "spire"

    pal_volc = resolve_palette_for_theme("volcanic_fortress")
    assert pal_volc.foundation == "minecraft:obsidian"

    pal = DynamicPalette(foundation="minecraft:nonexistent_block")
    assert pal.foundation == "minecraft:stone_bricks"


def test_backup_recovery_on_corrupted_files(tmp_path: Path) -> None:
    t1 = RLTrainer(data_dir=tmp_path)
    t1.run_training_batch(episodes=2)
    t1.save_state()
    t1.run_training_batch(episodes=2)
    t1.save_state()
    expected_ep = t1.episode

    (tmp_path / "q_table.npz").write_bytes(b"corrupted-bytes")
    (tmp_path / "training_stats.json").write_text("{bad json", encoding="utf-8")

    t2 = RLTrainer(data_dir=tmp_path)
    assert t2.episode >= expected_ep - 2
    assert t2.episode > 0
