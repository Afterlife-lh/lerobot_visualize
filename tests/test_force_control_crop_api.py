"""Flask integration on temporary synthetic datasets, without robot access."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import app as web
from tests.test_force_control_crop import make_editor, read_jsonl, write_jsonl


def make_dataset(root: Path) -> None:
    editor = make_editor(root)
    meta = root / "meta"
    meta.mkdir()
    definitions = {
        "observation.state": ("float32", [7]),
        "action": ("float32", [7]),
        "observation.joint_current_amps": ("float32", [6]),
        "observation.gripper_torque_nm": ("float32", [1]),
        "timestamp": ("float32", [1]),
        "frame_index": ("int64", [1]),
        "episode_index": ("int64", [1]),
        "index": ("int64", [1]),
        "task_index": ("int64", [1]),
    }
    info = {
        "codebase_version": "v2.1",
        "robot_type": "piper",
        "fps": 30,
        "total_episodes": 2,
        "total_frames": 16,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            k: {"dtype": dtype, "shape": shape, "names": None}
            for k, (dtype, shape) in definitions.items()
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "pick bottles"}) + "\n", encoding="utf-8"
    )
    episode_meta = []
    for ordinal, episode in enumerate(editor.episode_data):
        frame = pd.DataFrame(
            {
                "observation.state": [
                    np.full(7, i, dtype=np.float32) for i in range(8)
                ],
                "action": [np.full(7, i * 10, dtype=np.float32) for i in range(8)],
                "observation.joint_current_amps": [
                    np.full(6, i * 0.1, dtype=np.float32) for i in range(8)
                ],
                "observation.gripper_torque_nm": [
                    np.array([i * 0.01], dtype=np.float32) for i in range(8)
                ],
                "timestamp": np.arange(8, dtype=np.float32) / 30,
                "frame_index": np.arange(8),
                "episode_index": episode,
                "index": np.arange(8) + ordinal * 8,
                "task_index": 0,
            }
        )
        path = root / "data/chunk-000" / f"episode_{episode:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        episode_meta.append(
            {"episode_index": episode, "length": 8, "tasks": ["pick bottles"]}
        )
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in episode_meta), encoding="utf-8"
    )


class ForceControlCropApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        make_dataset(self.source)
        self.client = web.app.test_client()
        self.body = {
            "input_path": str(self.source),
            "output_path": str(self.base / "output"),
            "auto_length_iqr": True,
            "trim_force_control": True,
            "skip_video_stats": True,
        }

    def test_page_has_exact_unchecked_label_and_payload(self) -> None:
        page = self.client.get("/batch-tools").get_data(as_text=True)
        self.assertIn("是否裁剪电流力控（李豪课题用）", page)
        self.assertIn('<input id="trim-force-control" type="checkbox">', page)
        with self.client.get("/static/batch_tools.js") as response:
            script = response.get_data(as_text=True)
        self.assertIn("trim_force_control: $('trim-force-control').checked", script)

    def test_preview_is_read_only_and_reports_alignment(self) -> None:
        response = self.client.post("/api/batch_tools/preview", json=self.body)
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(
            response.json["plan"]["force_control_crop"]["decision_frames"], 16
        )
        self.assertFalse((self.base / "output").exists())

    def test_run_exports_parquet_and_matching_reindexed_sidecars(self) -> None:
        response = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(response.status_code, 200, response.json)
        output = self.base / "output"
        self.assertTrue(response.json["result"]["force_control_crop"]["complete"])
        for new, original in enumerate((2, 5)):
            frame = pd.read_parquet(
                output / "data/chunk-000" / f"episode_{new:06d}.parquet"
            )
            decisions = read_jsonl(
                output / "dual_rate" / f"episode_{new:06d}_attempt_001/decisions.jsonl"
            )
            self.assertEqual(len(frame), len(decisions))
            self.assertTrue(
                all(row["source_episode_index"] == original for row in decisions)
            )
            self.assertTrue((frame["episode_index"] == new).all())
            np.testing.assert_array_equal(
                np.stack(frame["observation.joint_current_amps"]),
                np.stack(
                    pd.read_parquet(
                        self.source
                        / "data/chunk-000"
                        / f"episode_{original:06d}.parquet"
                    )["observation.joint_current_amps"]
                ),
            )
        self.assertFalse(web._save_progress["active"])
        self.assertEqual(web._save_progress["stage"], "done")

    def test_unchecked_option_keeps_legacy_save_without_sidecar_requirement(
        self,
    ) -> None:
        shutil.rmtree(self.source / "dual_rate")
        self.body["trim_force_control"] = False
        response = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(response.status_code, 200, response.json)
        self.assertNotIn("force_control_crop", response.json["plan"])
        self.assertFalse((self.base / "output/dual_rate").exists())

    def test_missing_sidecar_blocks_preview_before_output_creation(self) -> None:
        shutil.rmtree(self.source / "dual_rate")
        response = self.client.post("/api/batch_tools/preview", json=self.body)
        self.assertEqual(response.status_code, 400)
        self.assertIn("dual_rate", response.json["error"])
        self.assertFalse((self.base / "output").exists())

    def test_gap_warning_is_previewed_and_exported_without_dropping_data(self) -> None:
        path = self.source / "dual_rate/episode_000005_attempt_002/samples.jsonl"
        rows = read_jsonl(path)
        rows[17]["sample_monotonic_s"] += 0.004
        rows[17]["feedback_time_1_s"] = rows[17]["receive_time_s"] - 0.084
        write_jsonl(path, [row for i, row in enumerate(rows) if not 10 <= i <= 16])
        preview = self.client.post("/api/batch_tools/preview", json=self.body)
        self.assertEqual(preview.status_code, 200, preview.json)
        quality = preview.json["plan"]["force_control_crop"]["quality"]
        self.assertEqual(quality["issue_counts"]["sample_gap"], 1)
        self.assertEqual(quality["stale_feedback_samples"], 1)
        self.assertEqual(quality["warning_episodes"][0]["original_episode_index"], 5)
        result = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(result.status_code, 200, result.json)
        output = self.base / "output"
        report = json.loads(
            (output / "meta/force_control_quality.json").read_text(encoding="utf-8")
        )
        self.assertTrue(report["complete"])
        self.assertEqual(report["auto_deleted_samples"], 0)
        self.assertEqual(report["episodes"][1]["samples"], 20)
        self.assertEqual(
            len(
                read_jsonl(
                    output / "dual_rate/episode_000001_attempt_001/samples.jsonl"
                )
            ),
            20,
        )
        self.assertEqual(
            report["episodes"][1]["examples"]["sample_gap"][0]["sample_index"], 10
        )
        self.assertAlmostEqual(report["episodes"][1]["max_sample_gap_ms"], 84)

    def test_nonfinite_current_is_rejected_during_read_only_preview(self) -> None:
        path = self.source / "dual_rate/episode_000005_attempt_002/samples.jsonl"
        rows = read_jsonl(path)
        rows[10]["current_2_A"] = float("nan")
        write_jsonl(path, rows)
        result = self.client.post("/api/batch_tools/preview", json=self.body)
        self.assertEqual(result.status_code, 400)
        self.assertIn("有限", result.json["error"])
        self.assertFalse((self.base / "output").exists())

    def test_existing_output_is_never_deleted_in_force_mode(self) -> None:
        output = self.base / "output"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("user data", encoding="utf-8")
        response = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(response.status_code, 500)
        self.assertIn("禁止覆盖", response.json["error"])
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "user data")

    def test_string_boolean_is_not_silently_enabled(self) -> None:
        self.body["trim_force_control"] = "false"
        response = self.client.post("/api/batch_tools/preview", json=self.body)
        self.assertEqual(response.status_code, 400)
        self.assertIn("布尔值", response.json["error"])

    def test_force_crop_cannot_silently_append_unmapped_datasets(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        plan = web.force_crop.prepare_force_control_crop(
            editor, batch_plan={"length_deletions": [], "static_trims": []}
        )
        with self.assertRaisesRegex(ValueError, "追加拼接"):
            editor.save_as(
                str(self.base / "output"),
                append_paths=[str(self.source)],
                force_control_crop=plan,
            )
        self.assertFalse((self.base / "output").exists())

    def test_video_trim_failure_cannot_fall_back_to_uncropped_video(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        plan = web.force_crop.prepare_force_control_crop(
            editor,
            batch_plan={
                "length_deletions": [],
                "static_trims": [
                    {"episode_index": 2, "delete_frames": [0, 7]},
                    {"episode_index": 5, "delete_frames": [0, 7]},
                ],
            },
        )
        for episode in (2, 5):
            video = self.source / "fake_videos" / f"episode_{episode}.mp4"
            video.parent.mkdir(exist_ok=True)
            video.write_bytes(b"synthetic, not a real video")
            editor._orig_video_files[episode] = {
                "observation.images.primary": str(video)
            }
            editor.delete_frames(episode, [0, 7])
        editor.info["features"]["observation.images.primary"] = {
            "dtype": "video",
            "shape": [8, 8, 3],
        }
        with (
            patch.object(web.DatasetEditor, "_probe_video_params", return_value={}),
            patch.object(web.DatasetEditor, "_reencode_video", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "禁止回退"):
                editor.save_as(
                    str(self.base / "output"),
                    skip_video_stats=True,
                    force_control_crop=plan,
                )
        self.assertFalse((self.base / "output/meta/force_control_crop.json").exists())


if __name__ == "__main__":
    unittest.main()
