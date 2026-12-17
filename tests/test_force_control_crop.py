"""Synthetic-only sidecar crop tests; no real dataset, robot, or network."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd

import force_control_crop as crop


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def make_editor(
    root: Path, *, episode_ids: tuple[int, ...] = (2, 5)
) -> SimpleNamespace:
    root.mkdir()
    data = {}
    for episode in episode_ids:
        data[episode] = pd.DataFrame(
            {"frame_index": range(8), "_orig_frame_idx": range(8)}
        )
        side = root / "dual_rate" / f"episode_{episode:06d}_attempt_002"
        side.mkdir(parents=True)
        start = 100 + 10 * episode
        decisions = [
            {
                "episode_index": episode,
                "frame_index": i,
                "decision_monotonic_s": start + i / 30,
                "frame_complete_monotonic_s": start + i / 30 + 0.015,
            }
            for i in range(8)
        ]
        samples = [
            {
                "sample_monotonic_s": start + i / 100,
                "receive_time_s": 1700000000 + i / 100,
                "gripper_feedback_time_s": 1700000000 + i / 100 - 0.002,
                "all_feedback_fresh": True,
                "status_ok": True,
                **{
                    f"feedback_time_{j}_s": 1700000000 + i / 100 - 0.002
                    for j in range(1, 7)
                },
                **{
                    f"q_feedback_time_{j}_s": 1700000000 + i / 100 - 0.002
                    for j in range(1, 7)
                },
                "gripper_position_mm": i,
                "gripper_effort_raw": i * 2,
                "episode_id": str(episode),
                "segment": episode,
                **{f"current_{j}_A": 0.1 * i for j in range(1, 7)},
                **{f"q_{j}_rad": 0.01 * i for j in range(1, 7)},
            }
            for i in range(27)
        ]
        commands = [
            {
                "episode_index": episode,
                "sent_monotonic_s": start + t,
                "q_cmd_sent_rad": [t] * 6,
                "gripper_cmd_sent_mm": 50,
            }
            for t in (-0.02, 0.015, 0.095, 0.18, 0.24)
        ]
        processed = [
            {
                "sample_monotonic_s": row["sample_monotonic_s"],
                "available_monotonic_s": row["sample_monotonic_s"] + 0.02,
                "filtered_current_A": [i * 0.1] * 6,
            }
            for i, row in enumerate(samples)
        ]
        for name, rows in (
            ("decisions.jsonl", decisions),
            ("samples.jsonl", samples),
            ("commands.jsonl", commands),
            ("processed.jsonl", processed),
        ):
            write_jsonl(side / name, rows)
        (side / "frames.jsonl").write_text("", encoding="utf-8")
        (side / "summary.json").write_text(
            json.dumps(
                {
                    "episode_index": episode,
                    "attempt": 2,
                    "accepted": True,
                    "start_monotonic_s": start,
                    "end_monotonic_s": start + 8 / 30,
                    "samples": len(samples),
                    "decisions": 8,
                    "commands": len(commands),
                }
            ),
            encoding="utf-8",
        )
    return SimpleNamespace(
        root=root,
        episode_data=data,
        episodes_meta=[{"episode_index": e} for e in episode_ids],
        _orig_indices={e: e for e in episode_ids},
        _orig_ep_lengths={e: 8 for e in episode_ids},
    )


def selection_plan() -> dict:
    return {
        "length_deletions": [{"episode_index": 2}],
        "static_trims": [{"episode_index": 5, "delete_frames": [0, 1, 6, 7]}],
    }


class ForceControlCropTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.editor = make_editor(self.base / "source")

    def prepare(self) -> crop.ForceControlCropPlan:
        return crop.prepare_force_control_crop(self.editor, batch_plan=selection_plan())

    def export(self, plan: crop.ForceControlCropPlan, *, name: str = "output") -> Path:
        output = self.base / name
        crop.validate_output_path(plan, output_root=output)
        (output / "meta").mkdir(parents=True)
        crop.export_force_control_crop(
            plan, output_root=output, progress_cb=lambda *args: None
        )
        return output

    def test_preflight_does_not_mutate_source_or_editor(self) -> None:
        before = {
            str(p.relative_to(self.editor.root)): p.read_bytes()
            for p in self.editor.root.rglob("*")
            if p.is_file()
        }
        plan = self.prepare()
        self.assertEqual(plan.preview()["episodes"], 1)
        self.assertEqual(plan.preview()["decision_frames"], 4)
        self.assertEqual(plan.episodes[0].input_frames, (2, 3, 4, 5))
        self.assertEqual(len(self.editor.episode_data[5]), 8)
        self.assertEqual(
            before,
            {
                str(p.relative_to(self.editor.root)): p.read_bytes()
                for p in self.editor.root.rglob("*")
                if p.is_file()
            },
        )

    def test_deleted_episode_and_rejected_attempt_are_not_exported(self) -> None:
        rejected = self.editor.root / "dual_rate/episode_000005_attempt_001"
        rejected.mkdir()
        (rejected / "summary.json").write_text(
            json.dumps({"accepted": False}), encoding="utf-8"
        )
        output = self.export(self.prepare())
        self.assertEqual(
            [p.name for p in (output / "dual_rate").iterdir()],
            ["episode_000000_attempt_001"],
        )

    def test_decisions_are_renumbered_without_rebasing_physical_clock(self) -> None:
        plan = self.prepare()
        output = self.export(plan)
        decisions = read_jsonl(
            output / "dual_rate/episode_000000_attempt_001/decisions.jsonl"
        )
        self.assertEqual([r["frame_index"] for r in decisions], [0, 1, 2, 3])
        self.assertEqual([r["source_frame_index"] for r in decisions], [2, 3, 4, 5])
        self.assertTrue(
            all(
                r["episode_index"] == 0 and r["source_episode_index"] == 5
                for r in decisions
            )
        )
        self.assertEqual(decisions[0]["decision_monotonic_s"], 150 + 2 / 30)

    def test_samples_currents_and_gripper_use_half_open_recording_interval(
        self,
    ) -> None:
        plan = self.prepare()
        output = self.export(plan)
        samples = read_jsonl(
            output / "dual_rate/episode_000000_attempt_001/samples.jsonl"
        )
        self.assertTrue(samples)
        self.assertTrue(
            all(
                plan.episodes[0].start_s
                <= r["sample_monotonic_s"]
                < plan.episodes[0].end_s
                for r in samples
            )
        )
        self.assertTrue(
            all(r["episode_id"] == "0" and r["segment"] == 0 for r in samples)
        )
        self.assertEqual(
            [r["gripper_position_mm"] for r in samples], list(range(7, 20))
        )
        self.assertEqual(samples[0]["current_1_A"], 0.1 * 7)
        self.assertEqual(samples[0]["gripper_effort_raw"], 14)

    def test_last_command_before_start_is_preserved_as_context(self) -> None:
        output = self.export(self.prepare())
        commands = read_jsonl(
            output / "dual_rate/episode_000000_attempt_001/commands.jsonl"
        )
        self.assertEqual(len(commands), 3)
        self.assertTrue(commands[0]["carry_in_context"])
        self.assertAlmostEqual(commands[0]["sent_monotonic_s"], 150.015)
        self.assertEqual([r["episode_index"] for r in commands], [0] * 3)

    def test_full_original_context_and_processed_availability_are_preserved(
        self,
    ) -> None:
        plan = self.prepare()
        source = plan.episodes[0].sidecar
        before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
        output = self.export(plan)
        context = output / "force_control_source/episode_000000"
        self.assertEqual(
            before, {p.name: p.read_bytes() for p in context.iterdir() if p.is_file()}
        )
        self.assertEqual(
            before, {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
        )
        processed = read_jsonl(
            output / "dual_rate/episode_000000_attempt_001/processed.jsonl"
        )
        self.assertTrue(
            all(
                abs(r["available_monotonic_s"] - r["sample_monotonic_s"] - 0.02) < 1e-9
                for r in processed
            )
        )
        manifest = json.loads(
            (output / "meta/force_control_crop.json").read_text(encoding="utf-8")
        )
        self.assertTrue(manifest["complete"] and manifest["requires_context_replay"])
        self.assertEqual(manifest["episode_mapping"][0]["original_episode_index"], 5)

    def test_second_crop_keeps_earliest_full_source_and_composes_frame_mapping(
        self,
    ) -> None:
        first = self.export(self.prepare())
        editor = SimpleNamespace(
            root=first,
            episode_data={
                0: pd.DataFrame({"frame_index": range(4), "_orig_frame_idx": range(4)})
            },
            episodes_meta=[{"episode_index": 0}],
            _orig_indices={0: 0},
            _orig_ep_lengths={0: 4},
        )
        plan = crop.prepare_force_control_crop(
            editor,
            batch_plan={
                "length_deletions": [],
                "static_trims": [{"episode_index": 0, "delete_frames": [0, 3]}],
            },
        )
        second = self.export(plan, name="second")
        rows = read_jsonl(
            second / "dual_rate/episode_000000_attempt_001/decisions.jsonl"
        )
        self.assertEqual([r["source_frame_index"] for r in rows], [3, 4])
        self.assertEqual(
            len(
                read_jsonl(second / "force_control_source/episode_000000/samples.jsonl")
            ),
            27,
        )

    def test_missing_sidecar_is_rejected(self) -> None:
        shutil.rmtree(self.editor.root / "dual_rate")
        with self.assertRaisesRegex(ValueError, "dual_rate"):
            self.prepare()

    def test_duplicate_accepted_attempt_is_rejected(self) -> None:
        source = self.editor.root / "dual_rate/episode_000005_attempt_002"
        shutil.copytree(source, source.with_name("episode_000005_attempt_003"))
        with self.assertRaisesRegex(ValueError, "多个 accepted"):
            self.prepare()

    def test_orphan_accepted_episode_from_old_after_is_rejected(self) -> None:
        source = self.editor.root / "dual_rate/episode_000005_attempt_002"
        extra = source.with_name("episode_000009_attempt_001")
        shutil.copytree(source, extra)
        summary = json.loads((extra / "summary.json").read_text(encoding="utf-8"))
        summary["episode_index"] = 9
        (extra / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "覆盖不一致"):
            self.prepare()

    def test_old_after_with_uncropped_sidecar_is_rejected(self) -> None:
        self.editor._orig_ep_lengths[5] = 6
        with self.assertRaisesRegex(ValueError, "旧 _after"):
            self.prepare()

    def test_noncontiguous_frame_selection_is_rejected(self) -> None:
        plan = {
            "length_deletions": [{"episode_index": 2}],
            "static_trims": [{"episode_index": 5, "delete_frames": [1, 3]}],
        }
        with self.assertRaisesRegex(ValueError, "连续片段"):
            crop.prepare_force_control_crop(self.editor, batch_plan=plan)

    def test_nonfinite_decision_time_is_rejected(self) -> None:
        path = self.editor.root / "dual_rate/episode_000005_attempt_002/decisions.jsonl"
        rows = read_jsonl(path)
        rows[2]["decision_monotonic_s"] = float("inf")
        write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "有限数值"):
            self.prepare()

    def test_output_cannot_overwrite_source_existing_or_parent_paths(self) -> None:
        plan = self.prepare()
        existing = self.base / "existing"
        existing.mkdir()
        for output in (
            self.editor.root,
            self.editor.root / "nested",
            self.base,
            existing,
        ):
            with self.subTest(output=output), self.assertRaises(ValueError):
                crop.validate_output_path(plan, output_root=output)

    def test_invalid_sample_time_never_marks_manifest_complete(self) -> None:
        plan = self.prepare()
        path = plan.episodes[0].sidecar / "samples.jsonl"
        rows = read_jsonl(path)
        rows[3]["sample_monotonic_s"] = rows[2]["sample_monotonic_s"]
        write_jsonl(path, rows)
        output = self.base / "bad"
        (output / "meta").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "严格递增"):
            crop.export_force_control_crop(
                plan, output_root=output, progress_cb=lambda *args: None
            )
        manifest = json.loads(
            (output / "meta/force_control_crop.json").read_text(encoding="utf-8")
        )
        self.assertFalse(manifest["complete"])


if __name__ == "__main__":
    unittest.main()
