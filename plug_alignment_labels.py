"""Offline PiPER alignment/insertion interval proposals and frame-identity labels."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np

import dataset_batch_tools as batch
from piper_force_runtime import gravity

FIELD = 'insertion_phase'
VERSION = 'piper_plug_alignment_insertion_v1'
FEATURE = {'dtype': 'float32', 'shape': [1], 'names': [FIELD]}
RULES = {'joint_speed_deg_s': 3.0, 'link6_speed_mm_s': 15.0,
         'minimum_pause_s': 0.3, 'median_frames': 5, 'slope_window_s': 0.2,
         'release_increase_mm': 5.0, 'release_sustain_s': 0.1,
         'interval_endpoints': 'inclusive', 'midpoint': 'floor((start+end)/2)',
         'automatic_selection': 'earliest strong candidate, otherwise earliest orientation candidate',
         'units': 'six joints in degrees, seventh channel gripper width in mm',
         'semantics': 'operator-defined alignment/insertion phase, not physical contact ground truth'}


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} 必须是整数帧索引。')
    return value


def _smooth(values: np.ndarray) -> np.ndarray:
    padded = np.pad(values, ((2, 2), (0, 0)), mode='edge')
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0), axis=-1)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    indices = np.flatnonzero(mask)
    if not indices.size:
        return []
    return [(int(part[0]), int(part[-1])) for part in
            np.split(indices, np.flatnonzero(np.diff(indices) > 3) + 1)]


def release_frame(gripper: np.ndarray, *, start: int, width: float, fps: float) -> int | None:
    """Confirm an opening by a sustained +5mm change; return its first crossing."""
    sustain = max(2, math.ceil(fps * RULES['release_sustain_s']))
    above = gripper >= width + RULES['release_increase_mm']
    for index in range(start + 1, len(gripper) - sustain + 1):
        if np.all(above[index:index + sustain]):
            return index
    return None


@lru_cache(maxsize=256)
def _detect(q_bytes: bytes, a_bytes: bytes, n: int, fps: float) -> dict[str, Any]:
    q = np.frombuffer(q_bytes, dtype='<f8').reshape(n, 7)
    a = np.frombuffer(a_bytes, dtype='<f8').reshape(n, 7)
    qs, targets = _smooth(q), _smooth(a)
    radius = max(1, round(fps * RULES['slope_window_s'] / 2))
    left = np.maximum(0, np.arange(n) - radius)
    right = np.minimum(n - 1, np.arange(n) + radius)
    dt = np.maximum((right - left) / fps, 1 / fps)
    state_speed = np.max(np.abs(qs[right, :6] - qs[left, :6]) / dt[:, None], axis=1)
    target_speed = np.max(np.abs(targets[right, :6] - targets[left, :6]) / dt[:, None], axis=1)
    xyz = np.asarray([gravity._forward_kinematics(np.deg2rad(row[:6]))[0][-1][:3, 3]
                      for row in qs])
    speed = np.linalg.norm(xyz[right] - xyz[left], axis=1) / dt * 1000
    grip_speed = np.abs(qs[right, 6] - qs[left, 6]) / dt
    low = (state_speed <= 3) & (target_speed <= 3) & (speed <= 15) & (grip_speed <= 3)
    candidates = []
    for start, end in _runs(low):
        if (end - start + 1) / fps < RULES['minimum_pause_s']:
            continue
        middle = (start + end) // 2
        if start < round(fps * .5) or end > n - 1 - round(fps * .5):
            continue
        if qs[middle, 1] <= 60 or qs[middle, 4] <= 25:
            continue
        width = float(np.median(qs[start:end + 1, 6]))
        release = release_frame(q[:, 6], start=middle, width=width, fps=fps)
        margin = max(1, round(fps * .7))
        before = float(np.max(state_speed[max(0, start-margin):start]))
        after = float(np.max(state_speed[end+1:min(n, end+1+margin)]))
        span = float(np.max(np.ptp(qs[start:end + 1, :6], axis=0)))
        future = qs[end+1:min(n, end+1+round(fps*1.2)), 6]
        release_soon = bool(future.size and np.max(future) > width+15)
        strong = bool(20 <= width <= 50 and before > 4 and after > 4 and span < 3 and not release_soon)
        candidates.append({'id': f'{start}:{end}', 'start_frame': start, 'end_frame': end,
                           'midpoint_frame': middle, 'duration_s': (end-start+1)/fps,
                           'gripper_width_mm': width, 'release_frame': release,
                           'strong': strong, 'state_speed_deg_s': float(np.median(state_speed[start:end+1])),
                           'target_speed_deg_s': float(np.median(target_speed[start:end+1])),
                           'link6_speed_mm_s': float(np.median(speed[start:end+1])),
                           'max_joint_span_deg': span})
    indices = batch._sample_indices(n, 260)
    return {'candidates': candidates, 'motion': {'x': indices.tolist(),
            'state_speed_deg_s': state_speed[indices].tolist(),
            'target_speed_deg_s': target_speed[indices].tolist(),
            'gripper_mm': q[indices, 6].tolist()}}


def _video_identity(editor: Any, episode: int) -> list[dict[str, Any]]:
    original = editor._orig_indices.get(episode, episode)
    videos = editor._orig_video_files.get(original, {})
    rows = []
    for camera in sorted(videos, key=lambda name: (name != 'wrist', name)):
        p = Path(videos[camera]).resolve(strict=True)
        stat = p.stat()
        rows.append({'camera': camera, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                     'url': '/api/batch_tools/plug_video?' + urlencode({
                         'input_path': str(editor.original_root), 'episode_index': episode, 'camera': camera})})
    return rows


def prepare_plan(editor: Any, *, batch_plan: dict[str, Any], overrides: Any = None) -> dict[str, Any]:
    fps = float(editor.info.get('fps', 0))
    if not math.isfinite(fps) or fps < 1:
        raise ValueError('插头标签要求有效的 fps。')
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError('plug_labels_overrides 必须为 episode 对象。')
    plan = copy.deepcopy(batch_plan)
    deleted = {int(r['episode_index']) for r in plan['length_deletions']}
    trims = {int(r['episode_index']): set(r['delete_frames']) for r in plan['static_trims']}
    valid_episodes = {str(int(meta['episode_index'])) for meta in editor.episodes_meta}
    if set(overrides) - valid_episodes:
        raise ValueError('手动标签引用了不存在的 episode，请重新预览。')
    rows = []
    for meta in editor.episodes_meta:
        episode = int(meta['episode_index'])
        if episode in deleted:
            continue
        frame = editor.episode_data[episode]
        n = len(frame)
        q = batch._vector_column_array(editor, episode, 'observation.state')
        a = batch._vector_column_array(editor, episode, 'action')
        if q is None or a is None or q.shape != (n, 7) or a.shape != (n, 7) or n < 2:
            raise ValueError(f'Episode {episode}: 需要 PiPER 7 维 state/action（六关节度数＋夹爪毫米）。')
        if not np.isfinite(q).all() or not np.isfinite(a).all():
            raise ValueError(f'Episode {episode}: state/action 含非有限值。')
        if not np.array_equal(frame['frame_index'], np.arange(n)):
            raise ValueError(f'Episode {episode}: frame_index 必须从0连续递增。')
        q_bytes, a_bytes = q.astype('<f8').tobytes(), a.astype('<f8').tobytes()
        detected = _detect(q_bytes, a_bytes, n, fps)
        candidates = copy.deepcopy(detected['candidates'])
        eligible = [r for r in candidates if r['strong'] and r['release_frame'] is not None]
        if not eligible:
            eligible = [r for r in candidates if r['release_frame'] is not None]
        selected = eligible[0] if eligible else (candidates[0] if candidates else None)
        override = overrides.get(str(episode), {})
        if not isinstance(override, dict) or set(override) - {'candidate_id', 'start_frame', 'release_frame', 'all_zero', 'confirmed'}:
            raise ValueError(f'Episode {episode}: 非法标签修订。')
        for key in ('all_zero', 'confirmed'):
            if key in override and not isinstance(override[key], bool):
                raise ValueError(f'Episode {episode}: {key} 必须是布尔值。')
        if 'candidate_id' in override:
            selected = next((r for r in candidates if r['id'] == override['candidate_id']), None)
            if selected is None:
                raise ValueError(f'Episode {episode}: 候选已改变，请重新检测。')
        start = selected['midpoint_frame'] if selected else None
        end = selected['release_frame'] if selected else None
        for key in ('start_frame', 'release_frame'):
            if key in override:
                value = _integer(override[key], f'Episode {episode} {key}')
                if not 0 <= value < n:
                    raise ValueError(f'Episode {episode}: 标签边界越界。')
                if key == 'start_frame':
                    start = value
                else:
                    end = value
        if 'start_frame' in override and 'release_frame' not in override:
            width = float(np.median(q[max(0,start-3):start+1, 6]))
            end = release_frame(q[:,6], start=start, width=width, fps=fps)
        all_zero = override.get('all_zero', False)
        if start is not None and end is not None and start > end and not all_zero:
            raise ValueError(f'Episode {episode}: 起点不能晚于松爪帧。')
        removed = trims.get(episode, set())
        keep = np.asarray([i for i in range(n) if i not in removed], dtype=int)
        original_frames = frame['_orig_frame_idx'].to_numpy(dtype=np.int64)
        positive = keep[(keep >= start) & (keep <= end)] if start is not None and end is not None and not all_zero else np.asarray([], dtype=int)
        complete = all_zero or (start is not None and end is not None and len(positive) > 0)
        reason = ''
        if not complete:
            reason = '未找到停顿候选，请手动指定边界或显式设为全0' if start is None else (
                '未检测到持续张开5mm的松爪反馈，请手动指定松爪帧或设为全0' if end is None else '正标签区间已被裁剪完全移除，请调整或设为全0')
        original_episode = int(editor._orig_indices.get(episode, episode))
        videos = _video_identity(editor, episode)
        source_hash = hashlib.sha256(q_bytes + a_bytes + original_frames.tobytes()).hexdigest()
        output_positive = np.flatnonzero(np.isin(keep, positive))
        status = 'all_zero' if all_zero else ('unresolved' if not complete else ('manual' if 'start_frame' in override or 'release_frame' in override else 'auto'))
        rows.append({'input_episode_index': episode, 'source_episode_index': original_episode,
                     'output_episode_index': len(rows), 'input_frame_count': n, 'output_frame_count': len(keep),
                     'start_frame': start, 'release_frame': end, 'selected_candidate_id': selected['id'] if selected else None,
                     'candidates': candidates, 'positive_frames': len(positive), 'zero_frames': len(keep)-len(positive),
                     'source_positive_frame_indices': original_frames[positive].tolist(),
                     'output_positive_start': int(output_positive[0]) if output_positive.size else None,
                     'output_positive_end': int(output_positive[-1]) if output_positive.size else None,
                     'status': status, 'reason': reason, 'all_zero': all_zero,
                     'confirmed': override.get('confirmed', False),
                     'needs_review': bool(not complete or not selected or not selected['strong'] or len(candidates)>1),
                     'source_fingerprint': source_hash, 'videos': videos,
                     'keep_start': int(keep[0]) if keep.size else None, 'keep_end': int(keep[-1]) if keep.size else None,
                     'motion': detected['motion']})
    labels = {'enabled': True, 'version': VERSION, 'field': FIELD, 'feature': copy.deepcopy(FEATURE),
              'fps': fps, 'rules': RULES, 'episodes': rows,
              'positive_frames': sum(r['positive_frames'] for r in rows),
              'zero_frames': sum(r['zero_frames'] for r in rows),
              'unresolved_episodes': sum(r['status']=='unresolved' for r in rows),
              'confirmed_episodes': sum(r['confirmed'] for r in rows),
              'replaces_existing_field': FIELD in editor.info.get('features', {})}
    identity = {'source_root': str(editor.original_root.resolve()), 'labels': labels,
                'deletions': plan['length_deletions'], 'trims': plan['static_trims']}
    labels['preview_token'] = hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
    plan['plug_labels'] = labels
    return plan


def validate_export(labels: dict[str, Any], token: Any) -> None:
    if token != labels['preview_token']:
        raise ValueError('插头标签预览已过期或参数已改变，请重新预览后再保存。')
    unresolved = [r['input_episode_index'] for r in labels['episodes'] if r['status']=='unresolved']
    if unresolved:
        raise ValueError(f'以下片段缺少标签边界：{unresolved}；请修订或显式设为全0。')


def apply_labels(editor: Any, labels: dict[str, Any]) -> None:
    by_source = {r['source_episode_index']: r for r in labels['episodes']}
    for episode, frame in editor.episode_data.items():
        row = by_source[int(editor._orig_indices.get(episode, episode))]
        mask = frame['_orig_frame_idx'].isin(row['source_positive_frame_indices'])
        if int(mask.sum()) != row['positive_frames']:
            raise ValueError(f'Episode {episode}: 标签与最终裁剪帧映射不一致。')
        frame[FIELD] = [np.array([value], dtype=np.float32) for value in mask]
    editor.info.setdefault('features', {})[FIELD] = copy.deepcopy(FEATURE)
    editor.modified = True


def write_manifest(output: Path, labels: dict[str, Any]) -> dict[str, Any]:
    manifest = copy.deepcopy(labels)
    for row in manifest['episodes']:
        row.pop('motion', None)
        for video in row['videos']:
            video.pop('url', None)
    manifest['complete'] = True
    path = output/'meta/plug_alignment_labels.json'
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return {'complete': True, 'field': FIELD, 'manifest': 'meta/plug_alignment_labels.json',
            'positive_frames': labels['positive_frames'], 'zero_frames': labels['zero_frames']}
