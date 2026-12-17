"""Batch force-zeroing for LeRobot datasets.

The operation is deliberately kept separate from the editor state: it loads a
dataset, subtracts one six-dimensional baseline per episode, and exports a new
dataset through ``DatasetEditor.save_as``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


DEFAULT_FORCE_KEY = "observation.force"
DEFAULT_BASELINE_FRAMES = 15
FORCE_DIMENSION = 6


def validate_paths(input_path: str, output_path: str):
    """Validate source/destination paths without creating or deleting anything."""
    if not str(input_path or "").strip():
        raise ValueError("请指定输入数据集路径")
    if not str(output_path or "").strip():
        raise ValueError("请指定输出数据集路径")

    input_root = Path(str(input_path)).expanduser().resolve()
    output_root = Path(str(output_path)).expanduser().resolve()

    if not input_root.is_dir():
        raise ValueError(f"输入路径不存在或不是目录: {input_root}")
    if not (input_root / "meta" / "info.json").is_file():
        raise ValueError(f"输入目录不是有效的 LeRobot 数据集（缺少 meta/info.json）: {input_root}")
    if input_root == output_root:
        raise ValueError("输出路径不能和输入路径相同，请另存为新目录")
    try:
        output_root.relative_to(input_root)
    except ValueError:
        pass
    else:
        raise ValueError("输出目录不能放在输入数据集目录内部，请选择旁边的新目录")
    if output_root.exists():
        raise FileExistsError(f"输出路径已存在，为避免覆盖已拒绝处理: {output_root}")

    return input_root, output_root


def _emit(progress_cb, stage, title, detail="", current=0, total=0):
    if progress_cb:
        progress_cb(stage, title, detail, int(current), int(total))


def _as_force_row(value, episode_index, frame_index):
    try:
        row = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"episode {episode_index} 第 {frame_index} 帧的力值无法转换为数值"
        ) from exc
    if row.size != FORCE_DIMENSION:
        raise ValueError(
            f"episode {episode_index} 第 {frame_index} 帧的力值维度为 {row.size}，"
            f"需要 {FORCE_DIMENSION} 维"
        )
    if not np.isfinite(row).all():
        raise ValueError(
            f"episode {episode_index} 第 {frame_index} 帧的力值包含 NaN 或 Inf"
        )
    return row


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except (OSError, ValueError):
        return []
    return rows


def _write_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def _write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _restore_original_image_stats(input_root, output_root, image_keys, episode_mapping):
    """Restore unchanged image/video stats after numeric-only recomputation.

    ``DatasetEditor.save_as(skip_video_stats=True)`` intentionally avoids
    invoking ffmpeg. Since this transform never changes videos, the original
    image statistics are still valid and can be copied back into the new stats
    files.
    """
    if not image_keys:
        return 0

    restored = 0
    source_global = _read_json(input_root / "meta" / "stats.json")
    target_global_path = output_root / "meta" / "stats.json"
    target_global = _read_json(target_global_path)
    if isinstance(source_global, dict) and isinstance(target_global, dict):
        for key in image_keys:
            if key in source_global:
                target_global[key] = source_global[key]
                restored += 1
        _write_json(target_global_path, target_global)

    source_episode_rows = _read_jsonl(input_root / "meta" / "episodes_stats.jsonl")
    target_episode_rows = _read_jsonl(output_root / "meta" / "episodes_stats.jsonl")
    if source_episode_rows and target_episode_rows:
        source_by_index = {
            int(row["episode_index"]): row.get("stats", {})
            for row in source_episode_rows
            if isinstance(row, dict) and "episode_index" in row
        }
        target_by_index = {
            int(row["episode_index"]): row
            for row in target_episode_rows
            if isinstance(row, dict) and "episode_index" in row
        }
        for output_index, input_index in episode_mapping:
            source_stats = source_by_index.get(int(input_index), {})
            target_row = target_by_index.get(int(output_index))
            if not isinstance(source_stats, dict) or not isinstance(target_row, dict):
                continue
            target_stats = target_row.setdefault("stats", {})
            for key in image_keys:
                if key in source_stats:
                    target_stats[key] = source_stats[key]
        _write_jsonl(output_root / "meta" / "episodes_stats.jsonl", target_episode_rows)

    return restored


def process_force_zero_dataset(
    editor_cls,
    input_path: str,
    output_path: str,
    progress_cb=None,
    force_key: str = DEFAULT_FORCE_KEY,
    baseline_frames: int = DEFAULT_BASELINE_FRAMES,
):
    """Subtract each episode's initial force baseline and export a new dataset.

    The baseline is the mean of the first ``baseline_frames`` samples in each
    episode. A shorter episode uses all of its available samples. The six
    channels are expected in the order declared by the dataset feature, usually
    ``fx, fy, fz, mx, my, mz``.
    """
    input_root, output_root = validate_paths(input_path, output_path)
    force_key = str(force_key or DEFAULT_FORCE_KEY).strip() or DEFAULT_FORCE_KEY
    try:
        baseline_frames = int(baseline_frames)
    except (TypeError, ValueError) as exc:
        raise ValueError("归零帧数必须是正整数") from exc
    if baseline_frames <= 0:
        raise ValueError("归零帧数必须是正整数")

    _emit(progress_cb, "load", "正在加载数据集", "读取 LeRobot 元数据与全部 episode...", 0, 1)
    editor = editor_cls(str(input_root))
    features = editor.info.get("features", {}) or {}
    feature_meta = features.get(force_key, {}) if isinstance(features, dict) else {}
    if force_key not in features:
        # A custom field can still be present in parquet even if old metadata
        # omitted it, so continue if the data column exists everywhere.
        feature_meta = {}

    episode_indices = [
        int(em["episode_index"])
        for em in editor.episodes_meta
        if em.get("episode_index") in editor.episode_data
    ]
    known_indices = set(episode_indices)
    episode_indices.extend(
        int(idx) for idx in sorted(editor.episode_data) if int(idx) not in known_indices
    )
    if not episode_indices:
        raise ValueError("输入数据集没有可处理的 episode")

    image_keys = [
        key for key, meta in features.items()
        if isinstance(meta, dict) and meta.get("dtype") in ("image", "video")
    ]
    storage_dtype = {
        "float16": np.float16,
        "float32": np.float32,
        "float64": np.float64,
    }.get(str(feature_meta.get("dtype", "float32")).lower(), np.float32)

    baselines = []
    for position, episode_index in enumerate(episode_indices, 1):
        df = editor.episode_data[episode_index]
        if force_key not in df.columns:
            raise ValueError(f"episode {episode_index} 缺少字段: {force_key}")
        if len(df) == 0:
            raise ValueError(f"episode {episode_index} 没有帧，无法计算前 {baseline_frames} 帧均值")

        matrix = np.vstack([
            _as_force_row(value, episode_index, frame_index)
            for frame_index, value in enumerate(df[force_key].tolist())
        ])
        used_frames = min(baseline_frames, len(matrix))
        baseline = matrix[:used_frames].mean(axis=0)
        corrected = (matrix - baseline).astype(storage_dtype)
        df[force_key] = [row for row in corrected]
        baselines.append({
            "input_episode_index": int(episode_index),
            "output_episode_index": int(position - 1),
            "used_frames": int(used_frames),
            "zero_value": baseline.tolist(),
        })
        _emit(
            progress_cb,
            "zero_force",
            "正在计算力值零点",
            f"已处理 episode {episode_index} ({position}/{len(episode_indices)})",
            position,
            len(episode_indices),
        )

    # The output is intentionally required to be absent. Check again after the
    # potentially long load/transform step before save_as starts writing.
    validate_paths(str(input_root), str(output_root))
    _emit(
        progress_cb,
        "save",
        "正在导出归零数据集",
        "写入 Parquet、视频和元数据；视频统计沿用原数据集，不重新解码视频...",
        0,
        1,
    )
    editor.save_as(
        str(output_root),
        progress_cb,
        skip_video_stats=True,
    )

    restored_image_stats = _restore_original_image_stats(
        input_root,
        output_root,
        image_keys,
        [(row["output_episode_index"], row["input_episode_index"]) for row in baselines],
    )
    report = {
        "operation": "force_zero",
        "method": "subtract_per_episode_initial_mean",
        "force_key": force_key,
        "force_dimension": FORCE_DIMENSION,
        "baseline_frames": baseline_frames,
        "input_dataset": str(input_root),
        "episodes": baselines,
    }
    _write_json(output_root / "meta" / "force_zero.json", report)
    total_frames = sum(len(editor.episode_data[idx]) for idx in episode_indices)
    result = {
        "path": str(output_root),
        "force_key": force_key,
        "episodes": len(episode_indices),
        "frames": int(total_frames),
        "baseline_frames": baseline_frames,
        "restored_image_stats": int(restored_image_stats),
    }
    _emit(
        progress_cb,
        "done",
        "力值归零完成",
        f"已输出到: {output_root}",
        1,
        1,
    )
    return result
