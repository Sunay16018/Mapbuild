"""Feature-based Linear Value Approximation + UCB / epsilon-greedy RL trainer driven by BuildScorer."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .build_scorer import BuildScorer, ScoreReport
from .config import settings
from .blueprint_schema import build_zone_matrix, resolve_palette_for_theme
from .modules_library import MODULE_VARIANTS, N_ACTIONS
from .wfc_engine import BlueprintSpec, WFCFailureError, WFCSolver, assemble_block_states

logger = logging.getLogger(__name__)

FEATURE_DIM = 18
MAX_TRAJECTORIES = 200
_DEFAULT_CONCEPTS = (
    "forest_manor",
    "copper_fortress",
    "ancient_ruins",
    "ice_temple",
    "steampunk_tower",
    "volcanic_fortress",
    "elf_treehouse",
)

_SCORER = BuildScorer()


class TrajectoryNotFoundError(KeyError):
    """Raised when RLHF feedback references an unknown build_id."""


class DuplicateVoteError(ValueError):
    """Raised when RLHF feedback is submitted more than once for the same build_id."""


def extract_features(
    cell: tuple[int, int, int],
    action_id: int,
    domain: np.ndarray,
    step_idx: int,
    total_cells: int,
    spec: BlueprintSpec,
    zones: list[list[str]],
) -> np.ndarray:
    """Extract 18-dimensional architectural feature vector phi(s, a) for Linear Value Approximation."""
    gx, gy, gz = domain.shape[:3]
    cx, cy, cz = cell
    v = MODULE_VARIANTS[action_id]
    zone = zones[cx][cz] if cx < len(zones) and cz < len(zones[cx]) else "main_hall"
    is_perim = 1.0 if (cx == 0 or cx == gx - 1 or cz == 0 or cz == gz - 1) else 0.0
    is_corner = 1.0 if (cx in (0, gx - 1) and cz in (0, gz - 1)) else 0.0

    # Neighbor occupancy / grounded support check
    grounded_below = 1.0 if cy == 0 else 0.0
    if cy > 0:
        below_valid = np.flatnonzero(domain[cx, cy - 1, cz])
        if len(below_valid) == 1 and MODULE_VARIANTS[int(below_valid[0])].base_name != "void_air":
            grounded_below = 1.0
        elif len(below_valid) > 1:
            grounded_below = 0.5

    collapsed_neighbors = 0
    non_void_neighbors = 0
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        nx, ny, nz = cx + dx, cy + dy, cz + dz
        if 0 <= nx < gx and 0 <= ny < gy and 0 <= nz < gz:
            valid_nb = np.flatnonzero(domain[nx, ny, nz])
            if len(valid_nb) == 1:
                collapsed_neighbors += 1
                if MODULE_VARIANTS[int(valid_nb[0])].base_name != "void_air":
                    non_void_neighbors += 1

    # Roof style alignment indicator
    roof_match = 0.0
    if cy == gy - 1 and "roof" in v.tags:
        rs = spec.roof_style
        if (
            (rs == "gabled" and v.base_name in ("roof_sloped", "roof_ridge"))
            or (rs == "hipped" and v.base_name in ("roof_sloped", "roof_corner"))
            or (rs == "flat_battlement" and v.base_name in ("balcony_copper", "roof_ridge", "tower_crown"))
            or (rs == "spire" and v.base_name in ("tower_crown", "roof_corner", "roof_sloped"))
        ):
            roof_match = 1.0

    phi = np.zeros(FEATURE_DIM, dtype=np.float64)
    phi[0] = 1.0  # Bias
    phi[1] = cy / float(max(gy - 1, 1))  # Normalized floor height
    phi[2] = 1.0 if cy == 0 else 0.0  # Ground layer
    phi[3] = 1.0 if cy == gy - 1 else 0.0  # Top roof layer
    phi[4] = is_perim  # Perimeter coordinate
    phi[5] = is_corner  # Corner coordinate
    phi[6] = step_idx / float(max(total_cells, 1))  # Collapse progression
    phi[7] = 1.0 if (zone == "tower" and "tower" in v.tags) else 0.0  # Tower zone fit
    phi[8] = 1.0 if (zone in ("garden", "courtyard") and ("garden" in v.tags or v.base_name in ("entrance_arch", "void_air"))) else 0.0
    phi[9] = 1.0 if (zone == "main_hall" and v.base_name != "void_air") else 0.0  # Main hall fill
    phi[10] = roof_match  # Roof style match
    phi[11] = grounded_below * (1.0 if v.base_name != "void_air" else 0.0)  # Grounded support
    phi[12] = 1.0 if (cy == 0 and is_perim > 0.5 and v.base_name == "entrance_arch") else 0.0  # Ground perimeter entrance
    phi[13] = 1.0 if (spec.grid_size[1] > 1 and v.base_name == "stair_core") else 0.0  # Multi-floor stair connectivity
    phi[14] = 1.0 if v.base_name in ("interior_library", "interior_hearth", "interior_bedroom", "interior_hall") else 0.0  # Livability
    phi[15] = 1.0 if v.base_name in ("wall_window", "wall_timber_frame", "corner_pillar", "balcony_copper") else 0.0  # Facade depth relief
    phi[16] = 1.0 if v.base_name in ("roof_sloped", "roof_corner", "roof_ridge") else 0.0  # Sloped eave roof
    phi[17] = (non_void_neighbors / 6.0) if collapsed_neighbors > 0 else 0.25  # Structural cohesion
    return phi


def evaluate_structure(
    action_grid: np.ndarray,
    spec: BlueprintSpec,
    apply_detailer: bool = True,
) -> tuple[float, dict[str, float]]:
    """Evaluate a WFC module grid using pure mathematical BuildScorer (0-100)."""
    blocks_3d = assemble_block_states(
        action_grid,
        theme=spec.theme,
        seed=spec.seed,
        palette=spec.palette or resolve_palette_for_theme(spec.theme),
        apply_detailer=apply_detailer,
    )
    report: ScoreReport = _SCORER.evaluate(blocks_3d, blueprint=spec, zones=spec.zones)
    breakdown = dict(report.subscores)
    breakdown["total_score"] = report.total_score
    return float(report.total_score), breakdown


def _initial_architect_weights() -> np.ndarray:
    """Sensible prior initialization for 18 architectural features."""
    w = np.zeros(FEATURE_DIM, dtype=np.float64)
    w[0] = 0.05
    w[7] = 0.35   # Tower zone match
    w[8] = 0.25   # Garden/courtyard zone match
    w[9] = 0.20   # Main hall solidity
    w[10] = 0.35  # Roof style match
    w[11] = 0.40  # Grounded support
    w[12] = 0.45  # Entrance arch on perimeter
    w[13] = 0.30  # Multi-floor stair core
    w[14] = 0.25  # Interior room richness
    w[15] = 0.30  # Facade depth (anti-boxiness)
    w[16] = 0.30  # Sloped roof eaves
    w[17] = 0.15  # Neighbor structural cohesion
    return w


class RLTrainer:
    """Thread-safe Feature-Based Linear Value Approximation + UCB / epsilon-greedy RL trainer."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or settings.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.weights_path = self.data_dir / "q_table.npz"
        self.stats_path = self.data_dir / "training_stats.json"
        self.traj_path = self.data_dir / "trajectories.jsonl"

        self._lock = threading.Lock()
        self.weights: np.ndarray = _initial_architect_weights()
        self.action_counts: np.ndarray = np.zeros(N_ACTIONS, dtype=np.int64)
        self.ucb_c: float = 0.35

        self.episode: int = 0
        self.total_steps: int = 0
        self.epsilon: float = settings.eps_start
        self.alpha: float = settings.alpha_start
        self.gamma: float = settings.gamma
        self.best_reward: float = 0.0
        self.reward_history: deque[float] = deque(maxlen=100)
        self.recent_sparkline: deque[float] = deque(maxlen=60)
        self.steps_per_sec: float = 0.0

        self._trajectories: dict[str, dict[str, Any]] = {}
        self._traj_order: deque[str] = deque(maxlen=MAX_TRAJECTORIES)

        self._run_event = asyncio.Event()
        self._run_event.set()
        self._stop_requested = False
        self._task: asyncio.Task[None] | None = None
        self._last_saved_steps = 0

        self._load_state()

    def _atomic_write_text(self, target: Path, text: str) -> None:
        tmp = target.with_suffix(target.suffix + ".tmp")
        bak = target.with_suffix(target.suffix + ".bak")
        tmp.write_text(text, encoding="utf-8")
        if target.exists():
            os.replace(target, bak)
        os.replace(tmp, target)

    def save_state(self) -> None:
        """Atomically persist Linear RL weights, action counts, training stats, and trajectories."""
        with self._lock:
            w_copy = self.weights.copy()
            c_copy = self.action_counts.copy()
            stats = {
                "episode": self.episode,
                "total_steps": self.total_steps,
                "epsilon": self.epsilon,
                "alpha": self.alpha,
                "best_reward": self.best_reward,
                "reward_history": list(self.reward_history),
                "recent_sparkline": list(self.recent_sparkline),
                "feature_dim": FEATURE_DIM,
            }
            traj_lines = [
                json.dumps(self._trajectories[bid])
                for bid in self._traj_order
                if bid in self._trajectories
            ]

        tmp_npz = self.weights_path.with_suffix(".npz.tmp")
        bak_npz = self.weights_path.with_suffix(".npz.bak")
        with open(tmp_npz, "wb") as f:
            np.savez_compressed(f, weights=w_copy, action_counts=c_copy)
        if self.weights_path.exists():
            os.replace(self.weights_path, bak_npz)
        os.replace(tmp_npz, self.weights_path)

        self._atomic_write_text(self.stats_path, json.dumps(stats, indent=2))
        self._atomic_write_text(self.traj_path, "\n".join(traj_lines) + ("\n" if traj_lines else ""))

    def _load_weights_file(self, path: Path) -> tuple[np.ndarray, np.ndarray] | None:
        if not path.exists():
            return None
        with np.load(path) as data:
            if "weights" not in data:
                return None
            w = data["weights"]
            if w.shape != (FEATURE_DIM,):
                raise ValueError(f"Weights shape mismatch: {w.shape} != {(FEATURE_DIM,)}")
            c = data["action_counts"] if "action_counts" in data else np.zeros(N_ACTIONS, dtype=np.int64)
            if c.shape != (N_ACTIONS,):
                c = np.zeros(N_ACTIONS, dtype=np.int64)
            return w.astype(np.float64, copy=False), c.astype(np.int64, copy=False)

    def _load_state(self) -> None:
        for candidate in (self.weights_path, self.weights_path.with_suffix(".npz.bak")):
            try:
                loaded = self._load_weights_file(candidate)
                if loaded is not None:
                    self.weights, self.action_counts = loaded
                    break
            except Exception as exc:
                logger.warning("Corrupted RL weights %s (%s); trying backup.", candidate, exc)

        for candidate in (self.stats_path, self.stats_path.with_suffix(".json.bak")):
            if not candidate.exists():
                continue
            try:
                stats = json.loads(candidate.read_text(encoding="utf-8"))
                self.episode = int(stats.get("episode", 0))
                self.total_steps = int(stats.get("total_steps", 0))
                self.epsilon = float(stats.get("epsilon", settings.eps_start))
                self.alpha = float(stats.get("alpha", settings.alpha_start))
                self.best_reward = float(stats.get("best_reward", 0.0))
                self.reward_history = deque(stats.get("reward_history", []), maxlen=100)
                self.recent_sparkline = deque(stats.get("recent_sparkline", []), maxlen=60)
                break
            except Exception as exc:
                logger.warning("Corrupted stats %s (%s); trying backup.", candidate, exc)

        if self.traj_path.exists():
            try:
                for line in self.traj_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    bid = rec["build_id"]
                    if len(self._traj_order) == MAX_TRAJECTORIES:
                        oldest = self._traj_order.popleft()
                        self._trajectories.pop(oldest, None)
                    self._traj_order.append(bid)
                    self._trajectories[bid] = rec
            except Exception as exc:
                logger.warning("Failed to load trajectories.jsonl: %s", exc)

    def _select_action(
        self,
        cell: tuple[int, int, int],
        valid_mask: np.ndarray,
        domain: np.ndarray,
        step_idx: int,
        total_cells: int,
        spec: BlueprintSpec,
        zones: list[list[str]],
        cell_weights: np.ndarray,
        epsilon: float,
        rng: np.random.Generator,
        use_ucb: bool = True,
    ) -> tuple[int, np.ndarray]:
        valid_ids = np.flatnonzero(valid_mask)
        if len(valid_ids) == 1:
            aid = int(valid_ids[0])
            phi = extract_features(cell, aid, domain, step_idx, total_cells, spec, zones)
            return aid, phi

        if float(rng.random()) < epsilon:
            w = cell_weights[valid_ids]
            w_sum = float(np.sum(w))
            probs = (w / w_sum) if w_sum > 0 else np.full(len(valid_ids), 1.0 / len(valid_ids))
            aid = int(rng.choice(valid_ids, p=probs))
            phi = extract_features(cell, aid, domain, step_idx, total_cells, spec, zones)
            return aid, phi

        with self._lock:
            w_vec = self.weights.copy()
            counts = self.action_counts[valid_ids].copy()
            total_t = max(2, self.total_steps + 2)

        log_t = math.log(total_t)
        best_val = -float("inf")
        best_aid = int(valid_ids[0])
        best_phi: np.ndarray | None = None

        for idx, aid_raw in enumerate(valid_ids):
            aid = int(aid_raw)
            phi = extract_features(cell, aid, domain, step_idx, total_cells, spec, zones)
            q_val = float(np.dot(w_vec, phi))
            ucb = self.ucb_c * math.sqrt(log_t / float(counts[idx] + 1)) if use_ucb else 0.0
            score = q_val + ucb + 0.04 * float(math.log1p(cell_weights[aid]))
            if score > best_val:
                best_val = score
                best_aid = aid
                best_phi = phi

        assert best_phi is not None
        return best_aid, best_phi

    def _update_linear_weights(self, phis: list[np.ndarray], target_score: float, lr: float) -> None:
        """Semi-gradient clipped update along discounted trajectory toward BuildScorer target."""
        # Center 0-100 BuildScorer around baseline 55 -> normalized target in [-1.1, +0.9]
        normalized_return = (target_score - 55.0) / 50.0
        t_len = len(phis)
        for idx in range(t_len - 1, -1, -1):
            phi = phis[idx]
            disc_target = normalized_return * (self.gamma ** (t_len - 1 - idx))
            pred = float(np.dot(self.weights, phi))
            err = max(-1.5, min(1.5, disc_target - pred))
            self.weights += lr * err * phi
        # Mild L2 weight regularization so millions of steps never overflow
        self.weights = np.clip(self.weights * 0.9998, -8.0, 8.0)

    def run_training_batch(self, episodes: int = 2) -> None:
        """Run a batch of Linear RL + WFC episodes directly scored by BuildScorer."""
        roofs = ("gabled", "hipped", "flat_battlement", "spire")
        batch_start = time.perf_counter()
        batch_steps = 0

        for _ in range(episodes):
            ep_seed = int(self.episode * 131 + 17)
            rng = np.random.default_rng(ep_seed)
            theme = _DEFAULT_CONCEPTS[int(rng.integers(0, len(_DEFAULT_CONCEPTS)))]
            gx = int(rng.integers(3, 5))
            gy = int(rng.integers(2, 4))
            gz = int(rng.integers(3, 5))
            tower_count = int(rng.integers(0, 3))
            garden_density = float(rng.uniform(0.0, 0.8))
            zones = build_zone_matrix((gx, gy, gz), tower_count=tower_count, garden_density=garden_density)

            spec = BlueprintSpec(
                grid_size=(gx, gy, gz),
                theme=theme,
                tower_count=tower_count,
                garden_density=garden_density,
                roof_style=roofs[int(rng.integers(0, len(roofs)))],
                seed=ep_seed,
                palette=resolve_palette_for_theme(theme),
                zones=zones,
            )
            solver = WFCSolver(spec)
            total_cells = gx * gy * gz
            ep_phis: list[np.ndarray] = []
            ep_actions: list[int] = []
            step_counter = [0]

            def selector(
                cell: tuple[int, int, int],
                mask: np.ndarray,
                domain: np.ndarray,
                _rng: np.random.Generator,
            ) -> int:
                cw = solver.cell_weights[cell[0], cell[1], cell[2]]
                act, phi = self._select_action(
                    cell,
                    mask,
                    domain,
                    step_counter[0],
                    total_cells,
                    spec,
                    solver.zones,
                    cw,
                    self.epsilon,
                    _rng,
                    use_ucb=True,
                )
                ep_phis.append(phi)
                ep_actions.append(act)
                step_counter[0] += 1
                return act

            try:
                action_grid, _ = solver.solve(action_selector=selector, max_backtracks=30, max_restarts=5)
            except WFCFailureError:
                continue

            total_score, _breakdown = evaluate_structure(action_grid, spec, apply_detailer=True)
            t_len = len(ep_phis)

            with self._lock:
                self._update_linear_weights(ep_phis, total_score, lr=self.alpha * 0.15)
                for act in ep_actions:
                    self.action_counts[act] += 1

                self.episode += 1
                self.total_steps += t_len
                batch_steps += t_len
                self.epsilon = max(settings.eps_min, self.epsilon * settings.eps_decay)
                self.alpha = max(settings.alpha_min, self.alpha * 0.998)
                self.reward_history.append(total_score)
                if total_score > self.best_reward:
                    self.best_reward = total_score
                if self.episode % 2 == 0 or len(self.recent_sparkline) < 5:
                    avg_now = float(np.mean(self.reward_history))
                    self.recent_sparkline.append(round(avg_now, 2))

        elapsed = max(time.perf_counter() - batch_start, 1e-4)
        self.steps_per_sec = round(batch_steps / elapsed, 1)

        if self.total_steps - self._last_saved_steps >= 500:
            self._last_saved_steps = self.total_steps
            self.save_state()

    def generate_with_policy(
        self,
        spec: BlueprintSpec,
        build_id: str,
    ) -> tuple[np.ndarray, ScoreReport]:
        """Generate a structure using the learned linear value policy (low epsilon=0.05) and score it."""
        if spec.palette is None:
            spec.palette = resolve_palette_for_theme(spec.theme)
        if spec.zones is None:
            spec.zones = build_zone_matrix(spec.grid_size, spec.tower_count, spec.garden_density)

        solver = WFCSolver(spec)
        total_cells = spec.grid_size[0] * spec.grid_size[1] * spec.grid_size[2]
        ep_phis: list[np.ndarray] = []
        step_counter = [0]

        def selector(
            cell: tuple[int, int, int],
            mask: np.ndarray,
            domain: np.ndarray,
            rng: np.random.Generator,
        ) -> int:
            cw = solver.cell_weights[cell[0], cell[1], cell[2]]
            act, phi = self._select_action(
                cell,
                mask,
                domain,
                step_counter[0],
                total_cells,
                spec,
                solver.zones,
                cw,
                0.05,
                rng,
                use_ucb=False,
            )
            ep_phis.append(phi)
            step_counter[0] += 1
            return act

        action_grid, _ = solver.solve(action_selector=selector)
        blocks_3d = assemble_block_states(
            action_grid,
            theme=spec.theme,
            seed=spec.seed,
            palette=spec.palette,
            apply_detailer=True,
        )
        report = _SCORER.evaluate(blocks_3d, blueprint=spec, zones=solver.zones)

        with self._lock:
            if len(self._traj_order) == MAX_TRAJECTORIES and build_id not in self._trajectories:
                oldest = self._traj_order.popleft()
                self._trajectories.pop(oldest, None)
            if build_id not in self._trajectories:
                self._traj_order.append(build_id)
            self._trajectories[build_id] = {
                "build_id": build_id,
                "theme": spec.theme,
                "phis": [[round(float(v), 5) for v in phi.tolist()] for phi in ep_phis],
                "voted": False,
            }
        return action_grid, report

    def apply_feedback(self, build_id: str, delta: float) -> int:
        """Apply +50 or -50 RLHF gradient update across saved 18-dim feature trajectories."""
        with self._lock:
            rec = self._trajectories.get(build_id)
            if rec is None:
                raise TrajectoryNotFoundError(f"Unknown build_id for feedback: {build_id}")
            if rec.get("voted"):
                raise DuplicateVoteError(f"Feedback already submitted for build_id: {build_id}")

            phis_raw: list[list[float]] = rec["phis"]
            t_len = len(phis_raw)
            scaled_delta = float(delta) / 50.0  # +1.0 or -1.0
            for idx, phi_list in enumerate(phis_raw):
                phi = np.asarray(phi_list, dtype=np.float64)
                credit = scaled_delta * (self.gamma ** (t_len - 1 - idx))
                self.weights += 0.08 * credit * phi
            self.weights = np.clip(self.weights, -8.0, 8.0)
            rec["voted"] = True
        self.save_state()
        return t_len

    def get_metrics(self) -> dict[str, Any]:
        """Return live training metrics for API/SSE."""
        with self._lock:
            explored_actions = int(np.count_nonzero(self.action_counts))
            coverage = round(explored_actions / float(max(1, N_ACTIONS)), 5)
            avg_100 = round(float(np.mean(self.reward_history)), 2) if self.reward_history else 0.0
            weight_norm = round(float(np.linalg.norm(self.weights)), 4)
            return {
                "episode": self.episode,
                "total_steps": self.total_steps,
                "epsilon": round(self.epsilon, 4),
                "alpha": round(self.alpha, 4),
                "avg_reward_100": avg_100,
                "best_reward": round(self.best_reward, 2),
                "steps_per_sec": self.steps_per_sec,
                "q_coverage": coverage,
                "feature_dim": FEATURE_DIM,
                "weight_norm": weight_norm,
                "status": "running" if self._run_event.is_set() else "paused",
                "recent_rewards": list(self.recent_sparkline),
            }

    def pause(self) -> None:
        self._run_event.clear()

    def resume(self) -> None:
        self._run_event.set()

    async def _training_loop(self) -> None:
        logger.info("Feature-based Linear RL background trainer started.")
        try:
            while not self._stop_requested:
                await self._run_event.wait()
                if self._stop_requested:
                    break
                await asyncio.to_thread(self.run_training_batch, 1)
                await asyncio.sleep(0.35)
        except asyncio.CancelledError:
            pass
        finally:
            self.save_state()
            logger.info("Feature-based Linear RL background trainer stopped and state saved.")

    def start_background(self) -> None:
        if self._task is None or self._task.done():
            self._stop_requested = False
            self._task = asyncio.create_task(self._training_loop())

    async def stop_background(self) -> None:
        self._stop_requested = True
        self._run_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.save_state()
