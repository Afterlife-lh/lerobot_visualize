"""End-label unit and Flask integration tests on disposable synthetic datasets."""

from __future__ import annotations

import hashlib
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

import app as web
import success_labels
from tests.test_force_control_crop_api import make_dataset
from tests.test_force_control_crop import read_jsonl, write_jsonl


def make_static_dataset(
    root: Path, *, lengths: tuple[int, ...] = (90,), fps: float = 30
) -> None:
    """The final moving window ends at frame 32; candidate success starts at 33."""
    (root / "meta").mkdir(parents=True)
    features = {
        "action": {"dtype": "float32", "shape": [7], "names": None},
        "observation.state": {"dtype": "float32", "shape": [7], "names": None},
        **{
            key: {"dtype": "int64", "shape": [1], "names": None}
            for key in (
                "frame_index",
                "episode_index",
                "index",
                "task_index",
            )
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    }
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "robot_type": "piper",
                "fps": fps,
                "features": features,
                "total_episodes": len(lengths),
                "total_frames": sum(lengths),
                "total_tasks": 1,
                "chunks_size": 1000,
                "data_path": "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            }
        ),
        encoding="utf-8",
    )
    write_jsonl(
        root / "meta/tasks.jsonl", [{"task_index": 0, "task": "put bottle in box"}]
    )
    write_jsonl(
        root / "meta/episodes.jsonl",
        [
            {"episode_index": ep, "length": count, "tasks": ["put bottle in box"]}
            for ep, count in enumerate(lengths)
        ],
    )
    start = 0
    for ep, count in enumerate(lengths):
        action = np.concatenate(
            (np.zeros(10), np.arange(1, 21) * 20, np.full(max(0, count - 30), 400))
        )[:count]
        frame = pd.DataFrame(
            {
                "observation.state": [
                    np.full(7, i, dtype=np.float32) for i in range(count)
                ],
                "action": [np.full(7, value, dtype=np.float32) for value in action],
                "timestamp": np.arange(count, dtype=np.float32) / fps,
                "frame_index": np.arange(count),
                "episode_index": ep,
                "index": np.arange(count) + start,
                "task_index": 0,
            }
        )
        path = root / "data/chunk-000" / f"episode_{ep:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        start += count


def snapshot(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


class SuccessLabelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        make_static_dataset(self.source)
        self.client = web.app.test_client()
        self.body = {
            "input_path": str(self.source),
            "output_path": str(self.base / "output"),
            "trim_static_edges": True,
            "add_success_labels": True,
            "motion_threshold": 1,
            "skip_video_stats": True,
        }

    def preview(self) -> dict:
        result = self.client.post("/api/batch_tools/preview", json=self.body)
        self.assertEqual(result.status_code, 200, result.json)
        return result.json["plan"]

    def run_export(self) -> tuple[dict, pd.DataFrame]:
        result = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(result.status_code, 200, result.json)
        output = self.base / "output"
        frame = pd.read_parquet(output / "data/chunk-000/episode_000000.parquet")
        return result.json, frame

    def replace_actions(self, values: np.ndarray) -> None:
        path = self.source / "data/chunk-000/episode_000000.parquet"
        frame = pd.read_parquet(path)
        frame["action"] = [np.full(7, value, dtype=np.float32) for value in values]
        frame.to_parquet(path, index=False)

    def test_exact_unchecked_label_and_payload(self) -> None:
        page = self.client.get("/batch-tools").get_data(as_text=True)
        self.assertIn("结束标志添加（秦锋实验用）", page)
        self.assertIn('<input id="add-success-labels" type="checkbox">', page)
        with self.client.get("/static/batch_tools.js") as response:
            self.assertIn(
                "add_success_labels: $('add-success-labels').checked",
                response.get_data(as_text=True),
            )

    def test_preview_read_only_reserves_first_second_not_last_second(self) -> None:
        before = snapshot(self.source)
        plan = self.preview()
        self.assertEqual(before, snapshot(self.source))
        self.assertFalse((self.base / "output").exists())
        row = plan["success_labels"]["episodes"][0]
        self.assertEqual(row["source_success_frame_indices"], list(range(33, 63)))
        self.assertEqual(row["detected_tail_frames"], 57)
        self.assertEqual(
            plan["static_trims"][0]["delete_frames"],
            list(range(6)) + list(range(63, 90)),
        )
        self.assertEqual(plan["keep_frames"], 57)
        self.assertEqual(plan["curve_previews"][0]["success_start"], 33)

    def test_export_labels_features_stats_indices_and_source_unchanged(self) -> None:
        before = snapshot(self.source)
        data, frame = self.run_export()
        np.testing.assert_array_equal(
            np.stack(frame["success"]).ravel(), [0] * 27 + [1] * 30
        )
        np.testing.assert_array_equal(
            np.stack(frame["observation.state"])[:, 0], np.arange(6, 63)
        )
        np.testing.assert_array_equal(frame["frame_index"], np.arange(57))
        np.testing.assert_allclose(frame["timestamp"], np.arange(57) / 30)
        self.assertEqual(np.stack(frame["action"]).shape, (57, 7))
        output = self.base / "output"
        info = json.loads((output / "meta/info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["features"]["success"], success_labels.SUCCESS_FEATURE)
        self.assertEqual(info["total_frames"], 57)
        stats = json.loads((output / "meta/stats.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(stats["success"]["mean"][0], 30 / 57)
        self.assertEqual(stats["success"]["count"], 57)
        self.assertIn(
            "success", read_jsonl(output / "meta/episodes_stats.jsonl")[0]["stats"]
        )
        manifest = json.loads(
            (output / "meta/success_labels.json").read_text(encoding="utf-8")
        )
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["positive_frames"], 30)
        self.assertTrue(data["result"]["success_labels"]["complete"])
        self.assertEqual(before, snapshot(self.source))

    def test_short_tail_kept_entirely(self) -> None:
        short = self.base / "short"
        make_static_dataset(short, lengths=(40,))
        self.body["input_path"] = str(short)
        plan = self.preview()
        row = plan["success_labels"]["episodes"][0]
        self.assertEqual(row["source_success_frame_indices"], list(range(33, 40)))
        self.assertEqual(plan["static_trims"][0]["trim_end"], 0)

    def test_fps_from_metadata_not_fixed_thirty(self) -> None:
        path = self.source / "meta/info.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["fps"] = 25
        path.write_text(json.dumps(info), encoding="utf-8")
        labels = self.preview()["success_labels"]
        self.assertEqual(labels["positive_frames"], 25)
        self.assertEqual(labels["episodes"][0]["retained_success_seconds"], 1)

    def test_noninteger_fps_never_keeps_more_than_one_second(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        editor.info["fps"] = 29.97
        plan = success_labels.prepare_plan(
            editor,
            batch_plan=web.batch_tools.build_batch_plan(editor),
            trim_static_edges=False,
            motion_threshold=1,
            margin_frames=0,
            min_static_frames=1,
            joint_indices=None,
        )
        self.assertLessEqual(
            plan["success_labels"]["episodes"][0]["retained_success_seconds"], 1
        )

    def test_no_tail_and_all_static_are_not_arbitrarily_labeled(self) -> None:
        for values in (np.arange(90) * 20, np.zeros(90)):
            with self.subTest(moving=bool(values[-1])):
                self.replace_actions(values)
                plan = self.preview()
                self.assertEqual(plan["success_labels"]["positive_frames"], 0)
                self.assertEqual(plan["success_labels"]["warning_episodes"], 1)

    def test_no_static_trim_selected_preserves_beginning_but_bounds_success_tail(
        self,
    ) -> None:
        self.body["trim_static_edges"] = False
        plan = self.preview()
        self.assertEqual(plan["keep_frames"], 63)
        self.assertEqual(plan["static_trims"][0]["trim_start"], 0)
        _, frame = self.run_export()
        self.assertEqual(len(frame), 63)
        np.testing.assert_array_equal(
            np.stack(frame["success"]).ravel(), [0] * 33 + [1] * 30
        )

    def test_disabled_preserves_legacy_trim_and_adds_no_label(self) -> None:
        self.body["add_success_labels"] = False
        plan = self.preview()
        self.assertNotIn("success_labels", plan)
        self.assertEqual(plan["keep_frames"], 27)
        data, frame = self.run_export()
        self.assertNotIn("success", frame)
        self.assertNotIn("success_labels", data["result"])
        self.assertFalse((self.base / "output/meta/success_labels.json").exists())

    def test_existing_success_is_rebuilt_only_in_output(self) -> None:
        path = self.source / "data/chunk-000/episode_000000.parquet"
        frame = pd.read_parquet(path)
        frame["success"] = [np.array([1.0], dtype=np.float32)] * len(frame)
        frame.to_parquet(path, index=False)
        self.assertTrue(self.preview()["success_labels"]["replaces_existing_success"])
        _, output = self.run_export()
        self.assertEqual(np.stack(output["success"]).sum(), 30)
        self.assertEqual(np.stack(pd.read_parquet(path)["success"]).sum(), 90)

    def test_margin_and_minimum_static_length_are_respected(self) -> None:
        self.body["margin_frames"] = 2
        labels = self.preview()["success_labels"]
        self.assertEqual(
            labels["episodes"][0]["source_success_frame_indices"], list(range(35, 65))
        )
        self.body["min_static_frames"] = 80
        self.assertEqual(self.preview()["success_labels"]["positive_frames"], 0)

    def test_iqr_deletion_precedes_labels_and_reindexing(self) -> None:
        source = self.base / "iqr"
        make_static_dataset(source, lengths=(200, 90, 90, 90, 90))
        self.body.update(input_path=str(source), auto_length_iqr=True)
        plan = self.preview()
        self.assertEqual(plan["length_deletions"][0]["episode_index"], 0)
        self.assertEqual(plan["success_labels"]["positive_frames"], 120)
        data, frame = self.run_export()
        self.assertEqual(data["result"]["remaining_episodes"], 4)
        self.assertEqual(frame["episode_index"].iloc[0], 0)
        manifest = json.loads(
            (self.base / "output/meta/success_labels.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            [row["source_episode_index"] for row in manifest["episodes"]], [1, 2, 3, 4]
        )
        self.assertEqual(manifest["episodes"][0]["output_success_start"], 27)

    def test_bad_values_rejected_in_read_only_preview(self) -> None:
        for key, value in (
            ("add_success_labels", "false"),
            ("motion_threshold", -1),
            ("margin_frames", -1),
            ("min_static_frames", 0),
            ("joint_indices", "12"),
        ):
            with self.subTest(key=key):
                body = {**self.body, key: value}
                response = self.client.post("/api/batch_tools/preview", json=body)
                self.assertEqual(response.status_code, 400, response.json)
                self.assertFalse((self.base / "output").exists())
        self.replace_actions(np.full(90, np.nan))
        self.assertEqual(
            self.client.post("/api/batch_tools/preview", json=self.body).status_code,
            400,
        )

    def test_missing_or_invalid_fps_rejected(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        for fps in (None, 0, -1, float("nan"), float("inf")):
            with self.subTest(fps=fps):
                editor.info["fps"] = fps
                with self.assertRaises((ValueError, TypeError)):
                    success_labels.prepare_plan(
                        editor,
                        batch_plan=web.batch_tools.build_batch_plan(editor),
                        trim_static_edges=False,
                        motion_threshold=1,
                        margin_frames=0,
                        min_static_frames=1,
                        joint_indices=None,
                    )

    def test_existing_and_nested_outputs_rejected_without_deleting_files(self) -> None:
        output = self.base / "output"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        response = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        for path in (self.source / "child", self.base):
            with self.subTest(path=path):
                self.body["output_path"] = str(path)
                response = self.client.post("/api/batch_tools/run", json=self.body)
                self.assertEqual(response.status_code, 500)
        self.assertTrue(self.source.exists())

    def test_curve_endpoint_uses_adjusted_retention_range(self) -> None:
        response = self.client.post(
            "/api/batch_tools/episode_curve", json={**self.body, "episode_index": 0}
        )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["curve"]["success_end"], 62)

    def test_success_identity_mismatch_stops_export(self) -> None:
        editor, plan = web._build_batch_editor_and_plan(self.body)
        web.batch_tools.apply_batch_plan(editor, plan)
        editor.episode_data[0].loc[27, "_orig_frame_idx"] = 10000
        with self.assertRaisesRegex(ValueError, "不一致"):
            success_labels.apply_labels(editor, plan["success_labels"])

    def test_force_sidecar_crop_uses_success_reserved_frames(self) -> None:
        source = self.base / "dual_rate_source"
        make_dataset(source)
        for ep in (2, 5):
            path = source / "data/chunk-000" / f"episode_{ep:06d}.parquet"
            frame = pd.read_parquet(path)
            # Last moving window ends at frame 6, frame 7 is success.
            frame["action"] = [
                np.full(7, value, dtype=np.float32)
                for value in (0, 0, 0, 20, 20, 20, 20, 20)
            ]
            frame.to_parquet(path, index=False)
        self.body.update(input_path=str(source), trim_force_control=True)
        plan = self.preview()
        self.assertEqual(plan["success_labels"]["positive_frames"], 2)
        self.assertEqual(plan["force_control_crop"]["decision_frames"], 16)
        data, frame = self.run_export()
        np.testing.assert_array_equal(np.stack(frame["success"]).ravel(), [0] * 7 + [1])
        self.assertTrue(data["result"]["force_control_crop"]["complete"])
        decisions = read_jsonl(
            self.base / "output/dual_rate/episode_000000_attempt_001/decisions.jsonl"
        )
        self.assertEqual(
            [row["source_frame_index"] for row in decisions], list(range(8))
        )

    def test_failed_video_cannot_be_copied_as_if_aligned(self) -> None:
        path = (
            self.source
            / "videos/chunk-000/observation.images.primary/episode_000000.mp4"
        )
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not video")
        with (
            patch.object(web.DatasetEditor, "_probe_video_params", return_value={}),
            patch.object(web.DatasetEditor, "_reencode_video", return_value=False),
        ):
            response = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(response.status_code, 500)
        self.assertIn("禁止回退", response.json["error"])
        self.assertFalse((self.base / "output/meta/success_labels.json").exists())

    def test_very_short_episode_warns_and_keeps_all_frames(self) -> None:
        short = self.base / "short"
        make_static_dataset(short, lengths=(3,))
        self.body["input_path"] = str(short)
        plan = self.preview()
        self.assertEqual(plan["keep_frames"], 3)
        self.assertEqual(plan["success_labels"]["positive_frames"], 0)
        _, frame = self.run_export()
        self.assertEqual(np.stack(frame["success"]).sum(), 0)

    def test_declared_missing_video_blocks_completed_label_manifest(self) -> None:
        path = self.source / "meta/info.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["features"]["observation.images.primary"] = {
            "dtype": "video",
            "shape": [16, 16, 3],
            "names": None,
        }
        path.write_text(json.dumps(info), encoding="utf-8")
        response = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(response.status_code, 500)
        self.assertIn("视频缺失", response.json["error"])
        self.assertFalse((self.base / "output/meta/success_labels.json").exists())

    def test_incorrect_encoded_frame_count_blocks_completed_manifest(self) -> None:
        path = self.source / "meta/info.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["features"]["observation.images.primary"] = {
            "dtype": "video",
            "shape": [16, 16, 3],
            "names": None,
        }
        path.write_text(json.dumps(info), encoding="utf-8")
        video = (
            self.source
            / "videos/chunk-000/observation.images.primary/episode_000000.mp4"
        )
        video.parent.mkdir(parents=True)
        video.write_bytes(b"synthetic fixture")
        with (
            patch.object(web.DatasetEditor, "_probe_video_params", return_value={}),
            patch.object(web.DatasetEditor, "_reencode_video", return_value=True),
            patch.object(
                web.DatasetEditor, "_probe_video_stream", return_value={"nb_frames": 90}
            ),
        ):
            response = self.client.post("/api/batch_tools/run", json=self.body)
        self.assertEqual(response.status_code, 500)
        self.assertIn("帧数不匹配", response.json["error"])
        self.assertFalse((self.base / "output/meta/success_labels.json").exists())

    def test_existing_success_preserved_when_feature_disabled(self) -> None:
        path = self.source / "data/chunk-000/episode_000000.parquet"
        frame = pd.read_parquet(path)
        frame["success"] = [np.array([1.0], dtype=np.float32)] * len(frame)
        frame.to_parquet(path, index=False)
        self.body["add_success_labels"] = False
        _, output = self.run_export()
        self.assertEqual(np.stack(output["success"]).sum(), len(output))

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg + ffprobe"
    )
    def test_real_video_frames_match_state_action_and_labels(self) -> None:
        path = self.source / "meta/info.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        for camera in ("primary", "wrist"):
            key = f"observation.images.{camera}"
            info["features"][key] = {
                "dtype": "video",
                "shape": [16, 16, 3],
                "names": None,
            }
            video = self.source / "videos/chunk-000" / key / "episode_000000.mp4"
            video.parent.mkdir(parents=True)
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (16, 16)
            )
            self.assertTrue(writer.isOpened())
            for i in range(90):
                writer.write(np.full((16, 16, 3), i * 2, dtype=np.uint8))
            writer.release()
        path.write_text(json.dumps(info), encoding="utf-8")
        _, frame = self.run_export()
        for camera in ("primary", "wrist"):
            output = (
                self.base
                / f"output/videos/chunk-000/observation.images.{camera}/episode_000000.mp4"
            )
            capture = cv2.VideoCapture(str(output))
            means = []
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                means.append(float(image.mean()))
            capture.release()
            self.assertEqual(len(means), len(frame))
            # Lossy fixture+output encoding may shift pixel intensity by a few levels.
            np.testing.assert_allclose(means, np.arange(6, 63) * 2, atol=7)
            self.assertGreater(means[27], means[26])


if __name__ == "__main__":
    unittest.main()
