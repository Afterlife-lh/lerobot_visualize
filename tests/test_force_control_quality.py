"""Pure synthetic signal/timestamp cases; no files or hardware required."""

from __future__ import annotations

import unittest

from force_control_quality import inspect_sample_quality, summarize_quality


def sample(stamp: float) -> dict:
    receive = 1700000000.0 + stamp
    return {
        "sample_monotonic_s": stamp,
        "receive_time_s": receive,
        "gripper_feedback_time_s": receive - 0.002,
        "gripper_position_mm": 20.0,
        "gripper_effort_raw": 0.1,
        "all_feedback_fresh": True,
        "status_ok": True,
        **{f"q_{j}_rad": 0.1 for j in range(1, 7)},
        **{f"current_{j}_A": 0.1 for j in range(1, 7)},
        **{f"feedback_time_{j}_s": receive - 0.002 for j in range(1, 7)},
        **{f"q_feedback_time_{j}_s": receive - 0.002 for j in range(1, 7)},
    }


class ForceQualityTests(unittest.TestCase):
    def test_healthy_100hz_uses_receive_clock_for_feedback_age(self) -> None:
        result = inspect_sample_quality(
            [sample(100 + i / 100) for i in range(10)], start_s=100, end_s=101
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["warning_samples"], 0)
        self.assertAlmostEqual(result["max_sample_gap_ms"], 10)

    def test_84ms_gap_is_located_without_deleting_samples(self) -> None:
        result = inspect_sample_quality(
            [sample(t) for t in [100, 100.01, 100.094]], start_s=100, end_s=101
        )
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["issue_counts"]["sample_gap"], 1)
        issue = result["examples"]["sample_gap"][0]
        self.assertEqual(issue["sample_index"], 2)
        self.assertAlmostEqual(issue["gap_ms"], 84)
        self.assertAlmostEqual(issue["relative_s"], 0.094)

    def test_boundary_gap_uses_previous_full_context_sample(self) -> None:
        result = inspect_sample_quality(
            [sample(99.94), sample(100.024)], start_s=100, end_s=100.04
        )
        self.assertEqual(result["samples"], 1)
        self.assertTrue(result["examples"]["sample_gap"][0]["crosses_crop_start"])

    def test_old_feedback_is_detected_even_when_source_flag_is_true(self) -> None:
        row = sample(100)
        for key in (
            "feedback_time_1_s",
            "q_feedback_time_4_s",
            "gripper_feedback_time_s",
        ):
            row[key] = row["receive_time_s"] - 0.084
        result = inspect_sample_quality([row], start_s=100, end_s=101)
        for name in (
            "current_feedback_age",
            "joint_feedback_age",
            "gripper_feedback_age",
        ):
            self.assertEqual(result["issue_counts"][name], 1)
        self.assertEqual(result["stale_feedback_samples"], 1)
        self.assertEqual(result["warning_samples"], 1)

    def test_missing_feedback_time_is_warning_not_silent_pass_or_failure(self) -> None:
        row = sample(100)
        del row["gripper_feedback_time_s"]
        result = inspect_sample_quality([row], start_s=100, end_s=101)
        self.assertEqual(result["issue_counts"]["feedback_time_missing"], 1)
        self.assertEqual(result["status"], "warning")

    def test_future_feedback_clock_is_reported(self) -> None:
        row = sample(100)
        row["feedback_time_1_s"] = row["receive_time_s"] + 0.01
        result = inspect_sample_quality([row], start_s=100, end_s=101)
        self.assertEqual(result["issue_counts"]["feedback_clock_anomaly"], 1)

    def test_detail_cap_preserves_total_counts(self) -> None:
        rows = [sample(100 + i / 100) for i in range(100)]
        for row in rows:
            del row["gripper_feedback_time_s"]
        result = inspect_sample_quality(rows, start_s=100, end_s=102)
        self.assertEqual(result["issue_counts"]["feedback_time_missing"], 100)
        self.assertEqual(len(result["examples"]["feedback_time_missing"]), 50)
        self.assertTrue(result["examples_truncated"]["feedback_time_missing"])

    def test_gap_in_trimmed_away_region_is_not_reported(self) -> None:
        result = inspect_sample_quality(
            [sample(t) for t in [100, 100.084, 100.094]], start_s=100.09, end_s=101
        )
        self.assertEqual(result["status"], "ok")

    def test_bad_sampling_clock_blocks_export_instead_of_warning(self) -> None:
        for stamps in ([100, 100], [100, 99], [100, float("nan")], [100, float("inf")]):
            with (
                self.subTest(stamps=stamps),
                self.assertRaisesRegex(ValueError, "严格递增"),
            ):
                inspect_sample_quality(
                    [sample(t) for t in stamps], start_s=100, end_s=101
                )

    def test_nonfinite_current_is_structural_error(self) -> None:
        row = sample(100)
        row["current_1_A"] = float("nan")
        with self.assertRaisesRegex(ValueError, "有限"):
            inspect_sample_quality([row], start_s=100, end_s=101)

    def test_summary_contains_both_original_and_output_episode_ids(self) -> None:
        report = inspect_sample_quality(
            [sample(100), sample(100.084)], start_s=100, end_s=101
        )
        report.update(
            input_episode_index=48, original_episode_index=48, output_episode_index=47
        )
        result = summarize_quality([report])
        self.assertEqual(result["warning_episode_count"], 1)
        self.assertEqual(result["warning_episodes"][0]["output_episode_index"], 47)
        self.assertEqual(result["issue_counts"]["sample_gap"], 1)
        self.assertEqual(result["auto_deleted_samples"], 0)


if __name__ == "__main__":
    unittest.main()
