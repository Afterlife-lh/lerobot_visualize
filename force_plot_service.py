"""Read-only PiPER plots: replay full 100Hz context, align causally to video."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np

import force_control_crop as crop
from piper_force_runtime import gravity
from piper_force_runtime.config import ForceFeaturesConfig
from piper_force_runtime.current import FilteredPredictor
from piper_force_runtime.nominal import estimate_nominal_force_base

MODEL_SHA256 = "abfd6171aa5baadd42837eb763d4b7a2ba8a3ebfa626a097fdf4e0c0f1367bb1"
MAX_AGE_S = 0.050  # Includes the predictor's two-sample (~20ms) availability delay.
PRESENTATION_FY = "observation.presentation.tool_fy_N"
PRESENTATION_EDITED = "observation.presentation.tool_fy_edited"


def _apply_presentation_fy(rows: list[dict[str, Any]], frame: Any) -> dict[str, Any] | None:
    """Apply explicitly stored display edits without changing replay/cache data."""
    present = {PRESENTATION_FY, PRESENTATION_EDITED}.intersection(frame.columns)
    if not present:
        return None
    if len(present) != 2:
        raise ValueError("展示用 Fy 必须同时包含修订值和逐帧修订标记")
    edited_count = 0
    for row, value, flag in zip(rows, frame[PRESENTATION_FY], frame[PRESENTATION_EDITED], strict=True):
        scalar = np.asarray(value, dtype=float).reshape(-1)
        marker = np.asarray(flag, dtype=float).reshape(-1)
        if scalar.shape != (1,) or marker.shape != (1,) or not np.isfinite(scalar).all():
            raise ValueError("展示用 Fy 和修订标记必须是有限的单通道值")
        if marker[0] not in (0.0, 1.0):
            raise ValueError("展示用 Fy 修订标记必须为0或1")
        if marker[0] == 0.0:
            continue
        original = row["force_tool_N"]
        if original is None:
            raise ValueError("展示修订不能将无效力样本伪装成有效测量")
        row["force_tool_original_N"] = list(original)
        row["force_tool_N"] = [original[0], float(scalar[0]), original[2]]
        row["presentation_fy_edited"] = True
        edited_count += 1
    return {"display_only": True, "coordinate_frame": "tool", "component": "Fy",
            "edited_frames": edited_count, "value_field": PRESENTATION_FY}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"预期 JSON 对象: {path}")
    return value


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("力控侧录路径越过数据集目录")
    return path


def _valid_feedback(row: dict[str, Any]) -> bool:
    required = [f"q_{j}_rad" for j in range(1, 7)] + [f"current_{j}_A" for j in range(1, 7)]
    if any(row.get(key) is None or not math.isfinite(float(row[key])) for key in required):
        return False
    fields = ([f"feedback_time_{j}_s" for j in range(1, 7)]
              + [f"q_feedback_time_{j}_s" for j in range(1, 7)] + ["gripper_feedback_time_s"])
    receive = row.get("receive_time_s")
    if receive is None or not math.isfinite(float(receive)):
        return False
    if any(row.get(key) is None or not math.isfinite(float(row[key])) for key in fields):
        return False
    ages = [float(receive) - float(row[key]) for key in fields]
    return (min(ages) >= -0.001 and max(ages) <= 0.030 + 1e-9
            and row.get("all_feedback_fresh") is True and row.get("status_ok") is True)


def _force(processed: dict[str, Any]) -> tuple[list[float] | None, list[float] | None, str]:
    q = np.radians(processed["q_deg"])
    estimate = estimate_nominal_force_base(
        processed["filtered_residual_A"], joint_positions_rad=q,
        feedback_valid=True, solver_success=True, config=ForceFeaturesConfig(),
    )
    if not estimate.force_valid:
        return None, None, estimate.reason
    transforms, _, _ = gravity._forward_kinematics(q)
    base = np.asarray(estimate.estimated_force_base_n)
    tool = transforms[-1][:3, :3].T @ base
    return base.tolist(), tool.tolist(), estimate.reason


class ForcePlotService:
    """Bounded per-editor cache; each dataset/session has independent filters."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()

    def episode(self, editor: Any, episode: int) -> dict[str, Any]:
        frame = editor.episode_data[episode].copy()
        original = editor._orig_indices.get(episode, episode)
        original_length = editor._orig_ep_lengths.get(original, len(frame))
        if not (self.root / "dual_rate").is_dir():
            return {"available": False, "episode_index": episode,
                    "message": "当前数据集没有 dual_rate/ 高频侧录，无法计算100Hz电流基线和末端力。"}
        sidecars = crop._accepted_sidecars(self.root)
        if original not in sidecars:
            raise ValueError(f"原始 episode {original} 缺少唯一的 accepted 高频侧录")
        sidecar, summary = sidecars[original]
        context = crop._context_source(self.root, sidecar, summary)
        model = Path(__file__).resolve().parent / "piper_force_runtime/model.json"
        watched = [model, sidecar / "summary.json", sidecar / "decisions.jsonl", context / "samples.jsonl"]
        watched.extend(path for path in sidecar.iterdir() if path.is_file())
        watched.extend(path for path in context.iterdir() if path.is_file())
        crop_path = self.root / "meta/force_control_crop.json"
        if crop_path.is_file():
            watched.append(crop_path)
        key = (original, original_length, tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns)
                                              for path in sorted(set(watched))))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = self._replay(original, original_length, sidecar, context, summary, model)
                if len(self._cache) > 8:
                    self._cache.popitem(last=False)
            self._cache.move_to_end(key)
            cached = self._cache[key]
        rows = []
        for current, original_frame in enumerate(frame["_orig_frame_idx"].tolist()):
            if (original_frame is None or not math.isfinite(float(original_frame))
                    or float(original_frame) != int(original_frame)
                    or not 0 <= int(original_frame) < len(cached["frames"])):
                item = self._empty("编辑生成的桥接帧没有对应的高频记录")
            else:
                item = cached["frames"][int(original_frame)]
            rows.append({"frame_index": current, **item})
        presentation = _apply_presentation_fy(rows, frame)
        return {"available": True, "episode_index": episode, "frames": rows,
                "metadata": {**cached["metadata"], "display_frames": len(rows),
                             "valid_current_frames": sum(row["filtered_current_A"] is not None for row in rows),
                             "valid_force_frames": sum(row["force_base_N"] is not None for row in rows),
                             **({"presentation": presentation} if presentation is not None else {})}}

    @staticmethod
    def _empty(reason: str) -> dict[str, Any]:
        return {"filtered_current_A": None, "filtered_residual_A": None,
                "force_base_N": None, "force_tool_N": None, "reason": reason,
                "sample_monotonic_s": None, "available_monotonic_s": None}

    def _validate_crop(self, original: int, sidecar: Path, context: Path, summary: dict) -> None:
        crop_path = self.root / "meta/force_control_crop.json"
        if not crop_path.is_file():
            if summary.get("requires_context_replay") or context != sidecar:
                raise ValueError("需要完整回放上下文，但缺少裁剪归档")
            return
        manifest = _json(crop_path)
        if manifest.get("complete") is not True or manifest.get("version") != crop.CROP_VERSION:
            raise ValueError("电流裁剪归档不完整或版本不支持")
        mappings = [row for row in manifest["episode_mapping"] if row["output_episode_index"] == original]
        if len(mappings) != 1:
            raise ValueError("电流裁剪映射不唯一或缺失")
        mapping = mappings[0]
        if mapping["replay_context_relative_path"] != summary.get("replay_context_relative_path"):
            raise ValueError("电流裁剪归档与侧录上下文路径不一致")
        for key, directory in (("source_sha256", context), ("output_sha256", sidecar)):
            if not {"samples.jsonl", "commands.jsonl", "summary.json"}.issubset(mapping[key]):
                raise ValueError("电流裁剪归档缺少必要校验和")
            for name, expected in mapping[key].items():
                if Path(name).name != name or _sha(_inside(directory, name)) != expected:
                    raise ValueError(f"力控来源文件校验失败: {directory.name}/{name}")

    def _replay(self, original: int, length: int, sidecar: Path, context: Path,
                summary: dict, model: Path) -> dict[str, Any]:
        self._validate_crop(original, sidecar, context, summary)
        if _sha(model) != MODEL_SHA256:
            raise ValueError("冻结电流模型校验失败，请恢复随程序附带的 model.json")
        decisions = list(crop._rows(sidecar / "decisions.jsonl"))
        if len(decisions) != length or [row["frame_index"] for row in decisions] != list(range(length)):
            raise ValueError("30Hz轨迹与 decisions 不对应，不能按当前帧编号套用未同步裁剪的侧录")
        times = [float(row["decision_monotonic_s"]) for row in decisions]
        if not times or not all(math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("决策时间必须有限且严格递增")
        predictor = FilteredPredictor(model)
        processed, barriers = [], []
        previous = previous_segment = None
        invalid = samples = 0
        for raw in crop._rows(context / "samples.jsonl"):
            stamp = float(raw["sample_monotonic_s"])
            if not math.isfinite(stamp) or (previous is not None and stamp <= previous):
                raise ValueError("高频样本时间必须有限且严格递增")
            if stamp > times[-1]:
                break  # Future samples are never used by a displayed decision.
            gap = previous is not None and stamp - previous > 0.030 + 1e-9
            segment_change = previous is not None and raw.get("segment", 1) != previous_segment
            valid = _valid_feedback(raw)
            if gap or segment_change or not valid:
                barriers.append(stamp)
                predictor.reset()
            samples += 1
            if valid:
                result = predictor.update(raw)
                if result is not None:
                    processed.append(result)
            else:
                invalid += 1
            previous, previous_segment = stamp, raw.get("segment", 1)
        available = [row["available_monotonic_s"] for row in processed]
        frames = []
        for decision in times:
            index = bisect_right(available, decision) - 1
            barrier = bisect_right(barriers, decision) - 1
            if (index < 0 or decision - processed[index]["sample_monotonic_s"] > MAX_AGE_S + 1e-9
                    or (barrier >= 0 and available[index] <= barriers[barrier])):
                frames.append(self._empty("滤波尚未就绪、反馈过期或采样中断"))
                continue
            row = processed[index]
            base, tool, reason = _force(row)
            frames.append({"filtered_current_A": row["filtered_current_A"],
                           "filtered_residual_A": row["filtered_residual_A"],
                           "force_base_N": base, "force_tool_N": tool, "reason": reason,
                           "sample_monotonic_s": row["sample_monotonic_s"],
                           "available_monotonic_s": row["available_monotonic_s"]})
        return {"frames": frames, "metadata": {
            "model_sha256": MODEL_SHA256, "filter": "因果中值5点 + EMA α=0.2",
            "residual": "滤波电流 - 滤波目标无接触模型预测电流",
            "alignment": "100Hz完整上下文回放；按30Hz视频决策时间选取已可用且未过期的最近样本",
            "prediction_delay_s": 0.02, "maximum_reference_age_s": MAX_AGE_S,
            "source_samples": samples, "invalid_feedback_samples": invalid,
            "force": "末端link6原点的名义三维力；基座系/末端系；单位N，仅作趋势估计",
            "force_solver": "V3 piper_nominal_wrench_v1; condition<=100; no extra smoothing",
            "reference_point": "link6_origin", "read_only": True,
            "context": context.relative_to(self.root).as_posix(),
        }}
