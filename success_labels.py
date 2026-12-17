"""Opt-in, current-frame success labels from the terminal stationary segment.

Stationarity is only a labeling heuristic: the operator must first confirm that
the source episodes really end in task success. No robot or model is imported.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import dataset_batch_tools as batch_tools

LABEL_VERSION = "terminal_static_success_v1"
RETAIN_SECONDS = 1.0
SUCCESS_FEATURE = {"dtype": "float32", "shape": [1], "names": ["success"]}


def validate_output_path(source: Path, output: Path) -> None:
    """Never overwrite an input, its ancestor, or an existing output."""
    source = source.resolve(strict=True)
    output = output.resolve()
    if (
        output == source
        or output.is_relative_to(source)
        or source.is_relative_to(output)
    ):
        raise ValueError("结束标志添加必须另存到独立新目录，不能与输入目录嵌套。")
    if output.exists():
        raise ValueError("结束标志添加禁止覆盖已有输出目录，请选择全新目录。")


def prepare_plan(
    editor: Any,
    *,
    batch_plan: dict[str, Any],
    trim_static_edges: bool,
    motion_threshold: float,
    margin_frames: int,
    min_static_frames: int,
    joint_indices: list[int] | None,
) -> dict[str, Any]:
    """Finalize the shared frame plan before video/force-sidecar preflight.

    Reserve the FIRST second of the otherwise deleted terminal static segment,
    not the final second of a possibly long pause. Label-only mode trims only
    the excess terminal pause, leaving the beginning unchanged.
    """
    fps = float(editor.info.get("fps", 0))
    if not math.isfinite(fps) or fps < 1:
        raise ValueError("结束标志添加要求 info.json 中有有限且不小于 1 的 fps。")
    if not math.isfinite(motion_threshold) or motion_threshold < 0:
        raise ValueError("结束标志添加的动作强度阈值必须为非负有限数值。")
    if margin_frames < 0 or min_static_frames < 1:
        raise ValueError("边界额外保留帧必须非负，最小静止段帧数必须至少为 1。")
    budget = max(1, math.floor(fps * RETAIN_SECONDS + 1e-9))
    plan = copy.deepcopy(batch_plan)
    deleted = {int(row["episode_index"]) for row in plan["length_deletions"]}
    trims = {int(row["episode_index"]): row for row in plan["static_trims"]}
    rows = []
    for meta in editor.episodes_meta:
        episode = int(meta["episode_index"])
        if episode in deleted:
            continue
        frame = editor.episode_data[episode]
        if "frame_index" not in frame or not np.array_equal(
            frame["frame_index"], np.arange(len(frame))
        ):
            raise ValueError(f"episode {episode}: frame_index 必须从 0 连续递增。")
        actions = batch_tools._vector_column_array(editor, episode, "action")
        if (
            actions is None
            or len(actions) != len(frame)
            or not np.isfinite(actions).all()
        ):
            raise ValueError(
                f"episode {episode}: action 缺失、维度不一致或含非有限数值，不能标注成功。"
            )
        if joint_indices and any(i < 0 or i >= actions.shape[1] for i in joint_indices):
            raise ValueError(f"episode {episode}: 判断静止的维度索引超出 action 范围。")
        detection = batch_tools.find_static_edge_trim(
            editor,
            episode,
            motion_threshold=motion_threshold,
            margin_frames=margin_frames,
            min_static_frames=min_static_frames,
            joint_indices=joint_indices,
        )
        tail_count = int(detection["trim_end"])
        count = min(budget, tail_count)
        tail_start = len(frame) - tail_count if count else None
        success_end = tail_start + count if count else None  # exclusive
        if count:
            trim = dict(detection)
            start_deleted = int(detection["trim_start"]) if trim_static_edges else 0
            trim.update(
                trim_start=start_deleted,
                trim_end=len(frame) - success_end,
                keep_start=start_deleted,
                keep_end=success_end - 1,
                delete_frames=list(range(start_deleted))
                + list(range(success_end, len(frame))),
                success_start=tail_start,
                success_end=success_end - 1,
                success_frames=count,
                reason="reserve first second of terminal static segment for success",
            )
            trims[episode] = trim
        original_episode = int(editor._orig_indices.get(episode, episode))
        original_frames = frame["_orig_frame_idx"].to_numpy(dtype=np.int64)
        success_original = (
            original_frames[tail_start:success_end].tolist() if count else []
        )
        removed = set(trims.get(episode, {}).get("delete_frames", []))
        start_in_output = (
            sum(i not in removed for i in range(tail_start)) if count else None
        )
        rows.append(
            {
                "input_episode_index": episode,
                "input_frame_count": len(frame),
                "source_episode_index": original_episode,
                "output_episode_index": len(rows),
                "source_success_frame_indices": success_original,
                "success_frame_count": count,
                "retained_success_seconds": count / fps,
                "detected_tail_frames": tail_count,
                "output_success_start": start_in_output,
                "output_success_end": start_in_output + count - 1 if count else None,
                "status": "labeled" if count else "no_terminal_static_segment",
                "reason": ""
                if count
                else (detection["reason"] or "no terminal static frames to trim"),
            }
        )
    plan["static_trims"] = list(trims.values())
    plan["trim_frame_count"] = sum(
        len(row["delete_frames"]) for row in plan["static_trims"]
    )
    plan["keep_frames"] = (
        plan["total_frames"] - plan["delete_episode_frames"] - plan["trim_frame_count"]
    )
    plan["success_labels"] = {
        "enabled": True,
        "version": LABEL_VERSION,
        "field": "success",
        "feature": copy.deepcopy(SUCCESS_FEATURE),
        "retain_seconds": RETAIN_SECONDS,
        "fps": fps,
        "frame_budget": budget,
        "positive_frames": sum(row["success_frame_count"] for row in rows),
        "labeled_episodes": sum(row["success_frame_count"] > 0 for row in rows),
        "warning_episodes": sum(row["success_frame_count"] == 0 for row in rows),
        "replaces_existing_success": "success" in editor.info.get("features", {})
        or any("success" in frame for frame in editor.episode_data.values()),
        "assumption": "operator confirms episodes end in success; stationarity is not semantic verification",
        "episodes": rows,
    }
    return plan


def apply_labels(editor: Any, label_plan: dict[str, Any]) -> None:
    """After all frame deletions, label by original frame identity, not offsets."""
    rows = {row["source_episode_index"]: row for row in label_plan["episodes"]}
    for episode, frame in editor.episode_data.items():
        original = int(editor._orig_indices.get(episode, episode))
        row = rows[original]
        mask = frame["_orig_frame_idx"].isin(row["source_success_frame_indices"])
        if int(mask.sum()) != row["success_frame_count"]:
            raise ValueError(
                f"episode {original}: 成功帧与最终裁剪计划不一致，停止导出。"
            )
        # Match LeRobot's [1] float32 feature, never append a channel to action.
        frame["success"] = [np.array([value], dtype=np.float32) for value in mask]
    editor.info.setdefault("features", {})["success"] = copy.deepcopy(SUCCESS_FEATURE)
    editor.modified = True


def write_manifest(output: Path, label_plan: dict[str, Any]) -> dict[str, Any]:
    """Only called after Parquet, videos, statistics and optional sidecar export."""
    manifest = {**label_plan, "complete": True}
    path = output / "meta/success_labels.json"
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "complete": True,
        "field": "success",
        "manifest": "meta/success_labels.json",
        "positive_frames": label_plan["positive_frames"],
        "labeled_episodes": label_plan["labeled_episodes"],
        "warning_episodes": label_plan["warning_episodes"],
    }
