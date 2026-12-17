"""Streaming quality warnings; never delete, interpolate, or rewrite samples."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

QUALITY_VERSION = "piper_dual_rate_quality_v1"
GAP_LIMIT_S = 0.030
AGE_LIMIT_S = 0.030
CLOCK_TOLERANCE_S = 0.001
MAX_EXAMPLES_PER_ISSUE = 50
ISSUES = (
    "sample_gap",
    "current_feedback_age",
    "joint_feedback_age",
    "gripper_feedback_age",
    "feedback_time_missing",
    "feedback_clock_anomaly",
    "source_feedback_not_fresh",
    "source_status_not_ok",
)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def inspect_sample_quality(
    rows: Iterable[Mapping[str, Any]],
    *,
    start_s: float,
    end_s: float,
) -> dict[str, Any]:
    """Check selected samples, including the gap from their prior context row."""
    counts = dict.fromkeys(ISSUES, 0)
    examples: dict[str, list[dict[str, Any]]] = {name: [] for name in ISSUES}
    maxima: dict[str, float | None] = {"current": None, "joint": None, "gripper": None}
    previous = None
    sample_count = warning_samples = stale_samples = 0
    max_gap = None
    required = (
        [f"q_{j}_rad" for j in range(1, 7)]
        + [f"current_{j}_A" for j in range(1, 7)]
        + ["gripper_position_mm", "gripper_effort_raw"]
    )
    groups = {
        "current": [f"feedback_time_{j}_s" for j in range(1, 7)],
        "joint": [f"q_feedback_time_{j}_s" for j in range(1, 7)],
        "gripper": ["gripper_feedback_time_s"],
    }
    for source_index, row in enumerate(rows):
        stamp = row.get("sample_monotonic_s")
        if not _is_number(stamp) or (previous is not None and stamp <= previous):
            raise ValueError(
                f"高频采样时间必须是有限数值且严格递增，来源样本 {source_index}。"
            )
        prior = previous
        previous = stamp
        if not start_s <= stamp < end_s:
            continue
        if any(not _is_number(row.get(key)) for key in required):
            raise ValueError(
                f"保留样本 {source_index} 缺少有限的六关节/电流/夹爪反馈。"
            )
        location = {
            "sample_index": sample_count,
            "source_sample_index": source_index,
            "sample_monotonic_s": stamp,
            "relative_s": stamp - start_s,
        }
        found: dict[str, Any] = {}
        if prior is not None:
            gap = stamp - prior
            max_gap = max(max_gap or 0, gap)
            if gap > GAP_LIMIT_S + 1e-9:
                found["sample_gap"] = {
                    "gap_ms": gap * 1000,
                    "previous_monotonic_s": prior,
                    "crosses_crop_start": prior < start_s,
                }
        receive = row.get("receive_time_s")
        missing = []
        clock_anomalies = []
        for group, fields in groups.items():
            stale = {}
            for field in fields:
                feedback = row.get(field)
                if not _is_number(receive) or not _is_number(feedback):
                    missing.append(field)
                    continue
                age = receive - feedback
                maxima[group] = max(maxima[group] or 0, age)
                if age < -CLOCK_TOLERANCE_S:
                    clock_anomalies.append({"field": field, "age_ms": age * 1000})
                if age > AGE_LIMIT_S + 1e-9:
                    stale[field] = age * 1000
            if stale:
                found[f"{group}_feedback_age"] = {"ages_ms": stale}
        if missing:
            found["feedback_time_missing"] = {
                "fields": missing,
                "receive_time_available": _is_number(receive),
            }
        if clock_anomalies:
            found["feedback_clock_anomaly"] = {"fields": clock_anomalies}
        if row.get("all_feedback_fresh") is False:
            found["source_feedback_not_fresh"] = {}
        if row.get("status_ok") is False:
            found["source_status_not_ok"] = {}
        warning_samples += bool(found)
        stale_samples += any(key.endswith("_feedback_age") for key in found)
        for issue, detail in found.items():
            counts[issue] += 1
            if len(examples[issue]) < MAX_EXAMPLES_PER_ISSUE:
                examples[issue].append({**location, **detail})
        sample_count += 1
    if not sample_count:
        raise ValueError("保留区间内没有高频样本。")
    return {
        "status": "warning" if warning_samples else "ok",
        "samples": sample_count,
        "warning_samples": warning_samples,
        "stale_feedback_samples": stale_samples,
        "issue_counts": counts,
        "max_sample_gap_ms": None if max_gap is None else max_gap * 1000,
        "max_feedback_age_ms": {
            key: None if value is None else value * 1000
            for key, value in maxima.items()
        },
        "examples": examples,
        "examples_truncated": {key: counts[key] > len(examples[key]) for key in ISSUES},
    }


def summarize_quality(reports: Iterable[dict[str, Any]]) -> dict[str, Any]:
    episodes = list(reports)
    warning_episodes = [row for row in episodes if row["status"] == "warning"]
    counts = {key: sum(row["issue_counts"][key] for row in episodes) for key in ISSUES}
    return {
        "version": QUALITY_VERSION,
        "policy": "warn_only_no_auto_deletion",
        "thresholds_ms": {
            "sample_gap": GAP_LIMIT_S * 1000,
            "feedback_age": AGE_LIMIT_S * 1000,
            "future_clock_tolerance": CLOCK_TOLERANCE_S * 1000,
        },
        "report": "meta/force_control_quality.json",
        "checked_episodes": len(episodes),
        "warning_episode_count": len(warning_episodes),
        "warning_samples": sum(row["warning_samples"] for row in episodes),
        "stale_feedback_samples": sum(
            row["stale_feedback_samples"] for row in episodes
        ),
        "issue_counts": counts,
        "max_sample_gap_ms": max(
            (row["max_sample_gap_ms"] or 0 for row in episodes), default=0
        ),
        "warning_episodes": [
            {
                key: row[key]
                for key in (
                    "input_episode_index",
                    "original_episode_index",
                    "output_episode_index",
                    "samples",
                    "warning_samples",
                    "issue_counts",
                    "max_sample_gap_ms",
                    "max_feedback_age_ms",
                )
            }
            for row in warning_episodes
        ],
        "auto_deleted_samples": 0,
    }
