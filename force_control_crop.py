"""Crop PiPER dual-rate sidecars without rebasing their physical clocks.

Main sidecars contain the selected recording interval. A portable, complete
source episode is archived separately for exact causal filter/history replay.
This module never imports a robot backend or estimates forces.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from force_control_quality import inspect_sample_quality, summarize_quality

CROP_VERSION = "piper_dual_rate_crop_v1"
Progress = Callable[[str, str, str, int, int], None]


@dataclass(frozen=True)
class EpisodeCrop:
    input_episode: int
    output_episode: int
    sidecar: Path
    context_source: Path
    input_frames: tuple[int, ...]
    decisions: tuple[dict[str, Any], ...]
    summary: dict[str, Any]
    start_s: float
    end_s: float


@dataclass(frozen=True)
class ForceControlCropPlan:
    source_root: Path
    episodes: tuple[EpisodeCrop, ...]
    deleted_episodes: tuple[int, ...]
    quality_reports: tuple[dict[str, Any], ...]

    def preview(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "version": CROP_VERSION,
            "episodes": len(self.episodes),
            "decision_frames": sum(len(ep.decisions) for ep in self.episodes),
            "deleted_source_episodes": list(self.deleted_episodes),
            "clock_policy": "original monotonic clock; never reset high-rate time to zero",
            "context_policy": "full source episode archived in force_control_source/",
            "requires_context_replay": True,
            "quality": summarize_quality(self.quality_reports),
        }


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"侧录必须为 JSON 对象: {path}:{line_number}")
            yield row


def _time(row: dict[str, Any], key: str, path: Path) -> float:
    if key not in row:
        raise ValueError(f"侧录缺少 {key}: {path}")
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"侧录时间不是有限数值: {path}, {key}")
    return value


def _accepted_sidecars(root: Path) -> dict[int, tuple[Path, dict[str, Any]]]:
    directory = root / "dual_rate"
    if not directory.is_dir():
        raise ValueError("未找到 dual_rate/；勾选电流力控裁剪需要原始双频采集数据集。")
    result = {}
    for path in sorted(directory.glob("episode_*_attempt_*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("accepted") is not True:
            continue
        episode = int(summary["episode_index"])
        if episode in result:
            raise ValueError(
                f"episode {episode} 存在多个 accepted 侧录，不能猜测对应关系。"
            )
        for name in ("samples.jsonl", "commands.jsonl", "decisions.jsonl"):
            if not (path.parent / name).is_file():
                raise ValueError(f"episode {episode} 缺少侧录文件 {name}")
        if (path.parent / "samples.jsonl").stat().st_size == 0:
            raise ValueError(f"episode {episode} 的高频样本文件为空。")
        result[episode] = (path.parent, summary)
    return result


def _context_source(root: Path, sidecar: Path, summary: dict[str, Any]) -> Path:
    relative = summary.get("replay_context_relative_path")
    if relative is None:
        return sidecar
    context = (root / str(relative)).resolve(strict=True)
    if (
        not context.is_relative_to(root / "force_control_source")
        or not context.is_dir()
    ):
        raise ValueError("原始上下文路径不在输入数据集内，拒绝读取外部路径。")
    return context


def _episode_crop(
    editor: Any,
    *,
    input_episode: int,
    output_episode: int,
    removed_frames: set[int],
    sidecar: Path,
    summary: dict[str, Any],
) -> EpisodeCrop:
    frame = editor.episode_data[input_episode]
    original_episode = editor._orig_indices.get(input_episode, input_episode)
    original_length = editor._orig_ep_lengths.get(original_episode, len(frame))
    decisions = list(_rows(sidecar / "decisions.jsonl"))
    if len(decisions) != original_length:
        raise ValueError(
            f"episode {original_episode}: 30Hz 原始帧数 {original_length} 与 decisions "
            f"行数 {len(decisions)} 不一致。可能是旧 _after 数据携带未裁剪侧录；"
            "请从未裁剪原始数据集重新操作，不能直接按当前编号套用。"
        )
    if int(summary.get("decisions", len(decisions))) != len(decisions):
        raise ValueError(
            f"episode {original_episode} 的 summary 与 decisions 行数不一致。"
        )
    previous = -math.inf
    for index, row in enumerate(decisions):
        stamp = _time(row, "decision_monotonic_s", sidecar)
        completion = _time(row, "frame_complete_monotonic_s", sidecar)
        if (
            int(row["episode_index"]) != original_episode
            or int(row["frame_index"]) != index
            or stamp <= previous
            or completion < stamp
        ):
            raise ValueError(
                f"episode {original_episode} 的决策编号/时间不连续或不合法。"
            )
        previous = stamp
    kept = frame.loc[
        ~frame["frame_index"].isin(removed_frames), "_orig_frame_idx"
    ].tolist()
    indices = tuple(int(index) for index in kept)
    if not indices or indices != tuple(range(indices[0], indices[-1] + 1)):
        raise ValueError("电流力控同步裁剪要求每条轨迹保留一个非空连续片段。")
    if indices[0] < 0 or indices[-1] >= len(decisions):
        raise ValueError(f"episode {original_episode} 的原始帧索引越界。")
    end = (
        float(decisions[indices[-1] + 1]["decision_monotonic_s"])
        if indices[-1] + 1 < len(decisions)
        else _time(summary, "end_monotonic_s", sidecar)
    )
    start = float(decisions[indices[0]]["decision_monotonic_s"])
    if not math.isfinite(end) or end <= float(
        decisions[indices[-1]]["decision_monotonic_s"]
    ):
        raise ValueError(f"episode {original_episode} 的裁剪结束时间不合法。")
    return EpisodeCrop(
        input_episode=original_episode,
        output_episode=output_episode,
        sidecar=sidecar,
        context_source=_context_source(editor.root, sidecar, summary),
        input_frames=indices,
        decisions=tuple(decisions[index] for index in indices),
        summary=summary,
        start_s=start,
        end_s=end,
    )


def prepare_force_control_crop(
    editor: Any, *, batch_plan: dict[str, Any]
) -> ForceControlCropPlan:
    """Read-only preflight before any editor mutation or output creation."""
    root = Path(editor.root).resolve(strict=True)
    sidecars = _accepted_sidecars(root)
    expected = {
        editor._orig_indices.get(int(meta["episode_index"]), int(meta["episode_index"]))
        for meta in editor.episodes_meta
    }
    if set(sidecars) != expected:
        raise ValueError(
            "输入 episodes 与 accepted 高频侧录覆盖不一致。可能是旧 _after 数据携带未裁剪侧录；"
            "请使用未裁剪原始版本。"
        )
    deleted = {int(row["episode_index"]) for row in batch_plan["length_deletions"]}
    trims = {
        int(row["episode_index"]): set(row["delete_frames"])
        for row in batch_plan["static_trims"]
    }
    crops = []
    for meta in editor.episodes_meta:
        current = int(meta["episode_index"])
        if current in deleted:
            continue
        original = editor._orig_indices.get(current, current)
        if original not in sidecars:
            raise ValueError(f"保留的 episode {original} 缺少唯一 accepted 高频侧录。")
        path, summary = sidecars[original]
        crops.append(
            _episode_crop(
                editor,
                input_episode=current,
                output_episode=len(crops),
                removed_frames=trims.get(current, set()),
                sidecar=path,
                summary=summary,
            )
        )
    reports = tuple(_quality_report(crop, source=crop.context_source) for crop in crops)
    return ForceControlCropPlan(root, tuple(crops), tuple(sorted(deleted)), reports)


def _quality_report(crop: EpisodeCrop, *, source: Path) -> dict[str, Any]:
    return {
        **inspect_sample_quality(
            _rows(source / "samples.jsonl"), start_s=crop.start_s, end_s=crop.end_s
        ),
        "input_episode_index": crop.input_episode,
        "original_episode_index": int(
            crop.summary.get("source_episode_index", crop.input_episode)
        ),
        "output_episode_index": crop.output_episode,
    }


def validate_output_path(plan: ForceControlCropPlan, *, output_root: Path) -> None:
    output = output_root.resolve()
    if (
        output == plan.source_root
        or output.is_relative_to(plan.source_root)
        or plan.source_root.is_relative_to(output)
    ):
        raise ValueError(
            "电流力控裁剪输出必须在输入数据集之外，且不能是输入目录的父目录。"
        )
    if output.exists():
        raise ValueError("电流力控裁剪必须另存为尚不存在的新目录，禁止覆盖已有数据。")


def _identity(row: dict[str, Any], crop: EpisodeCrop) -> dict[str, Any]:
    result = dict(row)
    result.setdefault("source_episode_index", crop.input_episode)
    result["episode_index"] = crop.output_episode
    if "episode_id" in result:
        result["episode_id"] = str(crop.output_episode)
    if "segment" in result:
        result["segment"] = crop.output_episode
    return result


def _write_rows(path: Path, rows: Iterator[dict[str, Any]]) -> int:
    count = 0
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    return count


def _selected_rows(
    crop: EpisodeCrop, *, filename: str, time_key: str
) -> Iterator[dict[str, Any]]:
    path = crop.sidecar / filename
    previous = -math.inf
    for row in _rows(path):
        stamp = _time(row, time_key, path)
        if stamp <= previous:
            raise ValueError(f"侧录时间必须严格递增: {path}")
        previous = stamp
        if crop.start_s <= stamp < crop.end_s:
            if filename == "samples.jsonl":
                required = [f"q_{j}_rad" for j in range(1, 7)] + [
                    f"current_{j}_A" for j in range(1, 7)
                ]
                required.extend(("gripper_position_mm", "gripper_effort_raw"))
                if any(
                    key not in row
                    or row[key] is None
                    or not math.isfinite(float(row[key]))
                    for key in required
                ):
                    raise ValueError(f"保留片段缺少有限的六关节/电流/夹爪反馈: {path}")
            yield _identity(row, crop)


def _selected_commands(crop: EpisodeCrop) -> Iterator[dict[str, Any]]:
    path = crop.sidecar / "commands.jsonl"
    carry = None
    previous = -math.inf
    for row in _rows(path):
        joints = row.get("q_cmd_sent_rad")
        if (
            not isinstance(joints, list)
            or len(joints) != 6
            or not all(math.isfinite(float(value)) for value in joints)
            or row.get("gripper_cmd_sent_mm") is None
            or not math.isfinite(float(row["gripper_cmd_sent_mm"]))
        ):
            raise ValueError(f"发送目标缺少合法的六关节/夹爪目标: {path}")
        stamp = _time(row, "sent_monotonic_s", path)
        if stamp <= previous:
            raise ValueError(f"发送目标时间必须严格递增: {path}")
        previous = stamp
        if stamp < crop.start_s:
            carry = row
            continue
        if carry is not None:
            context = _identity(carry, crop)
            context["carry_in_context"] = True
            yield context
            carry = None
        if stamp < crop.end_s:
            result = _identity(row, crop)
            result.pop("carry_in_context", None)
            yield result
    if carry is not None:
        context = _identity(carry, crop)
        context["carry_in_context"] = True
        yield context


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_document(path: Path, document: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _export_episode(
    crop: EpisodeCrop, *, output_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    target = (
        output_root / "dual_rate" / f"episode_{crop.output_episode:06d}_attempt_001"
    )
    target.mkdir(parents=True, exist_ok=False)
    context_relative = f"force_control_source/episode_{crop.output_episode:06d}"
    context = output_root / context_relative
    # Full context is intentional: EMA initialization and delayed derivatives
    # cannot be reconstructed exactly from only the selected recording interval.
    shutil.copytree(crop.context_source, context, symlinks=True)
    decisions = []
    for index, row in enumerate(crop.decisions):
        result = _identity(row, crop)
        result.setdefault("source_frame_index", int(row["frame_index"]))
        result["frame_index"] = index
        decisions.append(result)
    counts = {
        "decisions": _write_rows(target / "decisions.jsonl", iter(decisions)),
        "samples": _write_rows(
            target / "samples.jsonl",
            _selected_rows(
                crop, filename="samples.jsonl", time_key="sample_monotonic_s"
            ),
        ),
        "commands": _write_rows(target / "commands.jsonl", _selected_commands(crop)),
    }
    if counts["samples"] == 0:
        raise ValueError(f"episode {crop.input_episode} 的保留区间内没有高频样本。")
    quality = _quality_report(crop, source=context)
    for filename, time_key in (
        ("processed.jsonl", "sample_monotonic_s"),
        ("frames.jsonl", "receive_monotonic_s"),
    ):
        if (crop.sidecar / filename).is_file():
            counts[filename] = _write_rows(
                target / filename,
                _selected_rows(crop, filename=filename, time_key=time_key),
            )
    events = [
        {
            "event": "episode_start",
            "episode_index": crop.output_episode,
            "monotonic_s": crop.start_s,
        },
        {
            "event": "episode_end",
            "episode_index": crop.output_episode,
            "monotonic_s": crop.end_s,
            "accepted": True,
        },
    ]
    _write_rows(target / "events.jsonl", iter(events))
    metadata_path = crop.sidecar / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    metadata["force_control_crop"] = {
        "version": CROP_VERSION,
        "requires_context_replay": True,
        "replay_context_relative_path": context_relative,
        "note": "Replay the full archived source before selecting cropped decision times; do not restart filters here.",
    }
    _write_document(target / "metadata.json", metadata)
    summary = dict(crop.summary)
    summary.setdefault("source_episode_index", crop.input_episode)
    summary.setdefault("source_attempt", crop.summary.get("attempt"))
    summary.update(
        episode_index=crop.output_episode,
        attempt=1,
        accepted=True,
        start_monotonic_s=crop.start_s,
        end_monotonic_s=crop.end_s,
        samples=counts["samples"],
        decisions=counts["decisions"],
        commands=counts["commands"],
        sample_rate_observed_hz=counts["samples"] / (crop.end_s - crop.start_s),
        decision_rate_observed_hz=counts["decisions"] / (crop.end_s - crop.start_s),
        crop_version=CROP_VERSION,
        requires_context_replay=True,
        replay_context_relative_path=context_relative,
        quality_report_relative_path="meta/force_control_quality.json",
        quality_warning_samples=quality["warning_samples"],
    )
    _write_document(target / "summary.json", summary)
    mapping = {
        "input_episode_index": crop.input_episode,
        "original_episode_index": summary["source_episode_index"],
        "output_episode_index": crop.output_episode,
        "source_attempt": crop.summary.get("attempt"),
        "source_frame_indices": [int(row["source_frame_index"]) for row in decisions],
        "input_frame_start": crop.input_frames[0],
        "input_frame_end_exclusive": crop.input_frames[-1] + 1,
        "start_monotonic_s": crop.start_s,
        "end_monotonic_s_exclusive": crop.end_s,
        "counts": counts,
        "replay_context_relative_path": context_relative,
        "source_sha256": {
            p.name: _file_hash(p) for p in sorted(context.iterdir()) if p.is_file()
        },
        "output_sha256": {
            p.name: _file_hash(p) for p in sorted(target.iterdir()) if p.is_file()
        },
    }
    return mapping, quality


def export_force_control_crop(
    plan: ForceControlCropPlan, *, output_root: Path, progress_cb: Progress
) -> dict[str, Any]:
    """Write aligned sidecars into a newly exported dataset; never edit sources."""
    if (output_root / "dual_rate").exists() or (
        output_root / "force_control_source"
    ).exists():
        raise ValueError("输出中已存在高频侧录/上下文目录，拒绝覆盖。")
    result = {
        **plan.preview(),
        "complete": False,
        "source_root": str(plan.source_root),
        "episode_mapping": [],
    }
    manifest_path = output_root / "meta" / "force_control_crop.json"
    _write_document(manifest_path, result)
    quality_reports = []
    for index, crop in enumerate(plan.episodes, 1):
        progress_cb(
            "force_control",
            "正在裁剪电流和夹爪侧录",
            f"轨迹 {index}/{len(plan.episodes)}",
            index - 1,
            len(plan.episodes),
        )
        mapping, quality = _export_episode(crop, output_root=output_root)
        result["episode_mapping"].append(mapping)
        quality_reports.append(quality)
    sidecar_root = output_root / "dual_rate"
    sidecar_root.mkdir(exist_ok=True)
    for session in sorted((plan.source_root / "dual_rate").glob("session_*.json")):
        shutil.copy2(session, sidecar_root / session.name)
    result["quality"] = summarize_quality(quality_reports)
    _write_document(
        output_root / "meta/force_control_quality.json",
        {
            **result["quality"],
            "complete": True,
            "episodes": quality_reports,
        },
    )
    result["complete"] = True
    _write_document(manifest_path, result)
    progress_cb(
        "force_control",
        "电流和夹爪侧录裁剪完成",
        "已保留原始时钟、帧映射与完整滤波上下文",
        len(plan.episodes),
        len(plan.episodes),
    )
    return result
