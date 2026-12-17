"""Split mapping must not depend on the optional current cropping branch."""

from __future__ import annotations

import unittest

from dataset_export_metadata import remap_episode_splits


class ExportSplitTests(unittest.TestCase):
    def test_crop_reindexes_instead_of_inheriting_original_end(self) -> None:
        self.assertEqual(
            remap_episode_splits(
                (({"train": "0:80"}, old, new) for new, old in enumerate([0, 2, 79]))
            ),
            {"train": "0:3"},
        )

    def test_missing_splits_default_to_all_exported_episodes(self) -> None:
        self.assertEqual(
            remap_episode_splits([(None, 2, 0), ({}, 5, 1)]), {"train": "0:2"}
        )

    def test_train_and_validation_membership_is_preserved(self) -> None:
        splits = {"train": "0:5", "validation": "5:8"}
        self.assertEqual(
            remap_episode_splits([(splits, 2, 0), (splits, 5, 1)]),
            {"train": "0:1", "validation": "1:2"},
        )

    def test_deleted_validation_does_not_expand_training(self) -> None:
        self.assertEqual(
            remap_episode_splits([({"train": "0:5", "validation": "5:8"}, 2, 0)]),
            {"train": "0:1", "validation": "0:0"},
        )

    def test_all_training_append_rebuilds_combined_range(self) -> None:
        self.assertEqual(
            remap_episode_splits(
                [({"train": "0:80"}, 79, 0), ({"train": "0:40"}, 39, 1)]
            ),
            {"train": "0:2"},
        )

    def test_interleaved_append_cannot_silently_leak_validation(self) -> None:
        splits = {"train": "0:1", "validation": "1:2"}
        with self.assertRaisesRegex(ValueError, "不连续"):
            remap_episode_splits(
                [(splits, 0, 0), (splits, 1, 1), (splits, 0, 2), (splits, 1, 3)]
            )

    def test_empty_export_has_empty_training_range(self) -> None:
        self.assertEqual(remap_episode_splits([]), {"train": "0:0"})

    def test_malformed_splits_are_rejected(self) -> None:
        for interval in ["0:2:1", "-1:2", "3:1", "unknown"]:
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                remap_episode_splits([({"train": interval}, 0, 0)])


if __name__ == "__main__":
    unittest.main()
