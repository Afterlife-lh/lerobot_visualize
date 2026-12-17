"""Hardware-free force plots, causal alignment and editing regression tests."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import app as web
import force_plot_service as plots
from piper_force_runtime import gravity
from piper_force_runtime.config import ForceFeaturesConfig
from piper_force_runtime.nominal import piper_link6_jacobian, solve_nominal_force_from_jacobian


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def fixture(root: Path) -> SimpleNamespace:
    side = root / "dual_rate/episode_000000_attempt_001"
    side.mkdir(parents=True)
    samples = []
    for index in range(61):
        stamp = 9.75 + index / 100
        receive = 1700000000.0 + stamp
        q = np.radians([0, 60, -80, 10, 20, -20])
        samples.append({"sample_monotonic_s": stamp, "receive_time_s": receive,
                        "segment": 1, "all_feedback_fresh": True, "status_ok": True,
                        "gripper_position_mm": 3.2, "gripper_effort_raw": 0.0,
                        "gripper_feedback_time_s": receive - 0.002,
                        **{f"q_{j}_rad": float(q[j-1]) for j in range(1, 7)},
                        **{f"current_{j}_A": 0.1 * j + index * 0.001 for j in range(1, 7)},
                        **{f"feedback_time_{j}_s": receive - 0.002 for j in range(1, 7)},
                        **{f"q_feedback_time_{j}_s": receive - 0.002 for j in range(1, 7)}})
    write_rows(side / "samples.jsonl", samples)
    write_rows(side / "commands.jsonl", [])
    write_rows(side / "decisions.jsonl", [{"episode_index": 0, "frame_index": i,
                                           "decision_monotonic_s": 10 + i / 30} for i in range(9)])
    (side / "summary.json").write_text(json.dumps({"accepted": True, "episode_index": 0,
                                                   "end_monotonic_s": 10.3}), encoding="utf-8")
    editor = SimpleNamespace(root=root, _orig_indices={0: 0}, _orig_ep_lengths={0: 9},
                             episode_data={0: pd.DataFrame({"_orig_frame_idx": list(range(9))})})
    editor.force_plots = plots.ForcePlotService(root)
    return editor


class ForcePlotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.editor = fixture(self.root)

    def test_alignment_is_causal_and_survives_frame_and_episode_reindexing(self) -> None:
        before = {str(p): plots._sha(p) for p in self.root.rglob("*") if p.is_file()}
        result = self.editor.force_plots.episode(self.editor, 0)
        self.assertEqual(result["metadata"]["valid_current_frames"], 9)
        for index, row in enumerate(result["frames"]):
            self.assertLessEqual(row["available_monotonic_s"], 10 + index / 30)
            self.assertGreaterEqual(row["available_monotonic_s"] - row["sample_monotonic_s"], 0.019)
        self.editor.episode_data = {4: pd.DataFrame({"_orig_frame_idx": [1, 5, np.nan, 8]})}
        self.editor._orig_indices = {4: 0}
        edited = self.editor.force_plots.episode(self.editor, 4)["frames"]
        self.assertEqual(edited[0]["filtered_current_A"], result["frames"][1]["filtered_current_A"])
        self.assertEqual(edited[1]["filtered_residual_A"], result["frames"][5]["filtered_residual_A"])
        self.assertIsNone(edited[2]["filtered_current_A"])
        self.assertEqual(before, {str(p): plots._sha(p) for p in self.root.rglob("*") if p.is_file()})

    def test_stale_feedback_creates_a_gap_and_invalidates_cache(self) -> None:
        normal = self.editor.force_plots.episode(self.editor, 0)
        path = self.root / "dual_rate/episode_000000_attempt_001/samples.jsonl"
        rows = list(plots.crop._rows(path))
        for row in rows:
            if 10.04 <= row["sample_monotonic_s"] <= 10.10:
                row["q_feedback_time_3_s"] -= 0.1
        write_rows(path, rows)
        stale = self.editor.force_plots.episode(self.editor, 0)
        self.assertLess(stale["metadata"]["valid_current_frames"], normal["metadata"]["valid_current_frames"])
        self.assertIsNone(stale["frames"][2]["filtered_residual_A"])
        self.assertGreater(stale["metadata"]["invalid_feedback_samples"], 0)

    def test_presentation_changes_only_marked_tool_fy_and_never_mutates_cache(self) -> None:
        original = self.editor.force_plots.episode(self.editor, 0)
        frame = self.editor.episode_data[0]
        frame[plots.PRESENTATION_FY] = [[0.04]] * len(frame)
        frame[plots.PRESENTATION_EDITED] = [[float(i == 2)] for i in range(len(frame))]
        edited = self.editor.force_plots.episode(self.editor, 0)
        self.assertEqual(edited["metadata"]["presentation"]["edited_frames"], 1)
        for index, row in enumerate(edited["frames"]):
            before = original["frames"][index]
            self.assertEqual(row["force_base_N"], before["force_base_N"])
            self.assertEqual(row["filtered_residual_A"], before["filtered_residual_A"])
            if index == 2:
                self.assertEqual(row["force_tool_N"], [before["force_tool_N"][0], 0.04, before["force_tool_N"][2]])
                self.assertEqual(row["force_tool_original_N"], before["force_tool_N"])
            else:
                self.assertEqual(row, before)
        frame.drop(columns=[plots.PRESENTATION_FY, plots.PRESENTATION_EDITED], inplace=True)
        self.assertEqual(original, self.editor.force_plots.episode(self.editor, 0))

    def test_presentation_rejects_missing_markers_and_invalid_force_edits(self) -> None:
        frame = self.editor.episode_data[0]
        frame[plots.PRESENTATION_FY] = [[0.04]] * len(frame)
        with self.assertRaisesRegex(ValueError, "同时包含"):
            self.editor.force_plots.episode(self.editor, 0)
        with self.assertRaisesRegex(ValueError, "无效力"):
            plots._apply_presentation_fy([{"force_tool_N": None}], pd.DataFrame({
                plots.PRESENTATION_FY: [[0.04]], plots.PRESENTATION_EDITED: [[1.0]]}))

    def test_presentation_rejects_nonfinite_values_and_nonbinary_markers(self) -> None:
        for value, marker in ((float("nan"), 1.0), (0.04, 0.5), (0.04, float("nan"))):
            with self.assertRaises(ValueError):
                plots._apply_presentation_fy([{"force_tool_N": [1, 2, 3]}], pd.DataFrame({
                    plots.PRESENTATION_FY: [[value]], plots.PRESENTATION_EDITED: [[marker]]}))

    def test_crop_replays_prefix_context_and_checks_source_hashes(self) -> None:
        side = self.root / "dual_rate/episode_000000_attempt_001"
        context = self.root / "force_control_source/episode_000000"
        context.mkdir(parents=True)
        for name in ("samples.jsonl", "commands.jsonl", "summary.json"):
            (context / name).write_bytes((side / name).read_bytes())
        summary = plots._json(side / "summary.json")
        summary.update(requires_context_replay=True, replay_context_relative_path=context.relative_to(self.root).as_posix())
        (side / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        kept = [row for row in plots.crop._rows(side / "samples.jsonl") if row["sample_monotonic_s"] >= 10]
        write_rows(side / "samples.jsonl", kept)
        meta = self.root / "meta"
        meta.mkdir()
        (meta / "force_control_crop.json").write_text(json.dumps({"version": plots.crop.CROP_VERSION,
            "complete": True, "episode_mapping": [{"output_episode_index": 0,
                "replay_context_relative_path": summary["replay_context_relative_path"],
                "source_sha256": {p.name: plots._sha(p) for p in context.iterdir()},
                "output_sha256": {p.name: plots._sha(p) for p in side.iterdir()}}]}), encoding="utf-8")
        result = self.editor.force_plots.episode(self.editor, 0)
        self.assertIsNotNone(result["frames"][0]["filtered_current_A"])
        with (context / "samples.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("{}\n")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            self.editor.force_plots.episode(self.editor, 0)

    def test_future_samples_cannot_change_displayed_frames(self) -> None:
        first = self.editor.force_plots.episode(self.editor, 0)["frames"]
        path = self.root / "dual_rate/episode_000000_attempt_001/samples.jsonl"
        rows = list(plots.crop._rows(path))
        for row in rows:
            if row["sample_monotonic_s"] > 10 + 8 / 30:
                for joint in range(1, 7):
                    row[f"current_{joint}_A"] = 1000.0
        write_rows(path, rows)
        self.assertEqual(first, self.editor.force_plots.episode(self.editor, 0)["frames"])

    def test_api_missing_episode_and_no_sidecar(self) -> None:
        client = web.app.test_client()
        with patch.object(web, "_editor", self.editor):
            self.assertEqual(client.get('/api/episode/99/force-plots').status_code, 404)
            response = client.get('/api/episode/0/force-plots')
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.get_json()["available"])
            (self.root / "dual_rate").rename(self.root / "sidecar_offline")
            result = client.get('/api/episode/0/force-plots').get_json()
            self.assertFalse(result["available"])
            self.assertNotIn("frames", result)

    def test_force_solution_sign_reference_and_invalid_mask(self) -> None:
        q = np.radians([0, 60, -80, 10, 20, -20])
        jacobian = piper_link6_jacobian(q, reference_offset_link6_m=(0, 0, 0))
        expected = np.array([1.0, -2.0, 3.0, 0.1, -0.2, 0.3])
        residual = -(jacobian.T @ expected) / np.array(ForceFeaturesConfig().torque_per_amp_nm_per_a)
        result = solve_nominal_force_from_jacobian(residual, jacobian_base=jacobian,
                feedback_valid=True, solver_success=True, config=ForceFeaturesConfig())
        self.assertTrue(result.force_valid)
        np.testing.assert_allclose(result.estimated_force_base_n, expected[:3], atol=1e-10)
        base, tool, _ = plots._force({"q_deg": np.degrees(q), "filtered_residual_A": residual})
        transforms, _, _ = gravity._forward_kinematics(q)
        np.testing.assert_allclose(base, expected[:3], atol=1e-10)
        np.testing.assert_allclose(transforms[-1][:3, :3] @ tool, base, atol=1e-10)
        self.assertEqual(plots._force({"q_deg": [0]*6, "filtered_residual_A": [1]*6})[:2], (None, None))


if __name__ == "__main__":
    unittest.main()
