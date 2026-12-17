"""Common save/export metadata regression tests, using temporary datasets."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import app as web
from tests.test_force_control_crop_api import make_dataset


def make_video_dataset(root: Path) -> None:
    make_dataset(root)
    path = root / "meta/info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info.update(splits={"train": "0:80"}, total_videos=160, total_chunks=99)
    for camera in ("primary", "wrist"):
        info["features"][f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": [8, 8, 3],
            "names": None,
        }
    path.write_text(json.dumps(info), encoding="utf-8")
    # One camera is missing in episode 5: count actual exports, not N*cameras.
    for episode, camera in ((2, "primary"), (2, "wrist"), (5, "primary")):
        video = (
            root
            / "videos/chunk-000"
            / f"observation.images.{camera}"
            / f"episode_{episode:06d}.mp4"
        )
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"synthetic copy-only video fixture")


def read_info(root: Path) -> dict:
    return json.loads((root / "meta/info.json").read_text(encoding="utf-8"))


class ExportMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        make_video_dataset(self.source)

    def test_crop_rebuilds_info_with_and_without_current_option(self) -> None:
        for enabled in (False, True):
            with self.subTest(force_control_crop=enabled):
                editor = web.DatasetEditor(str(self.source))
                force_plan = None
                if enabled:
                    force_plan = web.force_crop.prepare_force_control_crop(
                        editor,
                        batch_plan={
                            "length_deletions": [{"episode_index": 2}],
                            "static_trims": [],
                        },
                    )
                editor.delete_episodes([2])
                output = self.base / f"output_{enabled}"
                editor.save_as(
                    str(output), skip_video_stats=True, force_control_crop=force_plan
                )
                info = read_info(output)
                self.assertEqual(info["total_episodes"], 1)
                self.assertEqual(info["total_frames"], 8)
                self.assertEqual(info["total_videos"], 1)
                self.assertEqual(info["total_chunks"], 1)
                self.assertEqual(info["splits"], {"train": "0:1"})
                self.assertEqual(len(list(output.glob("videos/**/*.mp4"))), 1)
        self.assertEqual(read_info(self.source)["total_videos"], 160)
        self.assertEqual(read_info(self.source)["splits"], {"train": "0:80"})

    def test_unchanged_save_counts_actual_video_files(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        output = self.base / "output"
        editor.save_as(str(output), skip_video_stats=True)
        info = read_info(output)
        self.assertEqual(info["total_videos"], 3)
        self.assertEqual(info["splits"], {"train": "0:2"})
        self.assertEqual(info["total_chunks"], 1)

    def test_append_updates_combined_range_video_and_chunk_counts(self) -> None:
        extra = self.base / "extra"
        make_video_dataset(extra)
        editor = web.DatasetEditor(str(self.source))
        editor.info["chunks_size"] = 2
        editor.delete_episodes([2])
        output = self.base / "output"
        editor.save_as(str(output), skip_video_stats=True, append_paths=[str(extra)])
        info = read_info(output)
        self.assertEqual(info["total_episodes"], 3)
        self.assertEqual(info["total_frames"], 24)
        self.assertEqual(info["total_videos"], 4)
        self.assertEqual(info["total_chunks"], 2)
        self.assertEqual(info["splits"], {"train": "0:3"})
        self.assertEqual(len(list(output.glob("videos/**/*.mp4"))), 4)

    def test_nontraining_split_is_not_reclassified_as_training(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        editor.info["splits"] = {"train": "0:5", "validation": "5:8"}
        output = self.base / "output"
        editor.save_as(str(output), skip_video_stats=True)
        self.assertEqual(
            read_info(output)["splits"], {"train": "0:1", "validation": "1:2"}
        )

    def test_empty_save_has_no_phantom_videos_or_chunks(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        editor.delete_episodes([2, 5])
        output = self.base / "output"
        editor.save_as(str(output), skip_video_stats=True)
        info = read_info(output)
        self.assertEqual(info["total_episodes"], 0)
        self.assertEqual(info["total_frames"], 0)
        self.assertEqual(info["total_videos"], 0)
        self.assertEqual(info["total_chunks"], 0)
        self.assertEqual(info["splits"], {"train": "0:0"})

    def test_invalid_split_plan_does_not_delete_existing_output(self) -> None:
        editor = web.DatasetEditor(str(self.source))
        editor.info["splits"] = {"train": "bad"}
        output = self.base / "output"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("keep existing data", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "区间"):
            editor.save_as(str(output), skip_video_stats=True)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep existing data")


if __name__ == "__main__":
    unittest.main()
