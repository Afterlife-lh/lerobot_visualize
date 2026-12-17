"""Build the explicitly curated, single-episode stapler presentation dataset."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from app import DatasetEditor
import force_control_crop as crop
from force_plot_service import PRESENTATION_EDITED, PRESENTATION_FY

SOURCE = Path('/home/lh/.cache/huggingface/lerobot/stapler/press_the_stapler_paper')
TARGET = SOURCE.with_name('press_the_stapler_paper_show')
STAGING = SOURCE.with_name('.press_the_stapler_paper_show_build_20261113')
SOURCE_EPISODE = 2
RAW_FY = 'observation.presentation.tool_fy_raw_N'
FORCE_VALID = 'observation.presentation.force_valid'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inventory(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def document(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def correct_boundaries(original: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    rows = original['frames']
    valid = np.asarray([row['force_tool_N'] is not None for row in rows])
    indices = np.flatnonzero(valid)
    if not np.array_equal(indices, np.arange(104, 256)):
        raise ValueError('Source force validity changed; re-review the requested boundary regions')
    values = np.asarray([row['force_tool_N'][1] if row['force_tool_N'] is not None else 0.0 for row in rows])
    near_zero = np.abs(values) <= 0.2
    steady_starts = [i for i in indices if i + 5 <= indices[-1] + 1 and valid[i:i+5].all() and near_zero[i:i+5].all()]
    if not steady_starts:
        raise ValueError('No five-frame near-zero reference interval')
    ranges = [(int(indices[0]), int(steady_starts[0] - 1)), (int(steady_starts[-1] + 5), int(indices[-1]))]
    if ranges != [(104, 137), (236, 255)]:
        raise ValueError(f'Unexpected boundary ranges: {ranges}')

    # Preserve deterministic fluctuations from the observed curve, not random noise.
    segment = values[indices]
    trend = np.convolve(np.pad(segment, (2, 2), mode='reflect'), np.array([1, 2, 3, 2, 1]) / 9, mode='valid')
    detail = np.zeros(len(rows))
    detail[indices] = segment - trend
    stable = detail[138:236]
    scale = max(float(np.percentile(np.abs(stable), 75)), 0.02)
    small_fluctuations = 0.08 * np.tanh(detail / scale)
    corrected = values.copy()
    edited = np.zeros(len(rows), dtype=bool)
    for start, end in ranges:
        corrected[start:end+1] = small_fluctuations[start:end+1]
        edited[start:end+1] = True
    blend = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 6))
    corrected[132:138] = (1 - blend) * corrected[132:138] + blend * values[138]
    corrected[236:242] = (1 - blend) * values[235] + blend * corrected[236:242]
    if not np.array_equal(corrected[~edited], values[~edited]):
        raise AssertionError('Correction modified samples outside the selected boundaries')
    if np.max(np.abs(corrected[edited])) > 0.2:
        raise AssertionError('Display edit exceeded the near-zero band')
    return corrected, edited, {
        'ranges_inclusive': [list(r) for r in ranges], 'edited_frames': int(edited.sum()),
        'near_zero_reference_band_N': 0.2, 'steady_reference_frames': 5,
        'detail_kernel': [1/9, 2/9, 3/9, 2/9, 1/9], 'detail_padding': 'reflect',
        'detail_scale_N': scale, 'detail_amplitude_N': 0.08, 'boundary_blend_frames': 6,
        'method': 'bounded observed local detail, zero-centered boundary replacement, cosine join to retained interior',
        'original_first_fy_N': float(values[104]), 'original_last_fy_N': float(values[255]),
        'edited_min_N': float(corrected[edited].min()), 'edited_max_N': float(corrected[edited].max()),
    }


def main() -> None:
    if TARGET.exists() or STAGING.exists():
        raise FileExistsError('Presentation target or staging already exists; refusing to overwrite')
    before = inventory(SOURCE)
    editor = DatasetEditor(str(SOURCE))
    original = editor.force_plots.episode(editor, SOURCE_EPISODE)
    corrected, edited, method = correct_boundaries(original)
    deleted = [m['episode_index'] for m in editor.episodes_meta if m['episode_index'] != SOURCE_EPISODE]
    plan = crop.prepare_force_control_crop(editor, batch_plan={
        'length_deletions': [{'episode_index': i} for i in deleted], 'static_trims': [],
    })
    frame = editor.episode_data[SOURCE_EPISODE]
    for key in (PRESENTATION_FY, RAW_FY, PRESENTATION_EDITED, FORCE_VALID):
        if key in frame.columns:
            raise ValueError(f'Source already contains presentation field {key}')
    frame[PRESENTATION_FY] = [[float(v)] for v in corrected]
    frame[RAW_FY] = [[float(row['force_tool_N'][1]) if row['force_tool_N'] is not None else 0.0] for row in original['frames']]
    frame[PRESENTATION_EDITED] = [[float(v)] for v in edited]
    frame[FORCE_VALID] = [[float(row['force_tool_N'] is not None)] for row in original['frames']]
    for key in (PRESENTATION_FY, RAW_FY, PRESENTATION_EDITED, FORCE_VALID):
        editor.info['features'][key] = {'dtype': 'float64', 'shape': [1], 'names': [key.rsplit('.', 1)[-1]], 'presentation_only': True}
    editor.info['repo_id'] = 'stapler/press_the_stapler_paper_show'
    editor.info['presentation'] = {
        'display_only': True, 'source_repo_id': 'stapler/press_the_stapler_paper',
        'source_episode_index': SOURCE_EPISODE, 'output_episode_index': 0,
        'coordinate_frame': 'tool', 'component': 'Fy',
        'report': 'meta/presentation_edit.json', 'force_validity_unchanged': True,
    }
    editor.delete_episodes(deleted)

    def progress(stage: str, title: str, detail: str = '', current: int = 0, total: int = 0) -> None:
        print('EXPORT', stage, current, total, title, flush=True)

    editor.save_as(str(STAGING), progress_cb=progress, force_control_crop=plan, strict_video_crop=True)
    loaded = DatasetEditor(str(STAGING))
    shown = loaded.force_plots.episode(loaded, 0)
    assert len(loaded.episodes_meta) == 1 and len(shown['frames']) == 323
    assert shown['metadata']['presentation']['edited_frames'] == 54
    assert shown['metadata']['valid_force_frames'] == original['metadata']['valid_force_frames'] == 152
    for i, (raw, display) in enumerate(zip(original['frames'], shown['frames'], strict=True)):
        for key in ('filtered_current_A', 'filtered_residual_A', 'force_base_N'):
            np.testing.assert_allclose(raw[key], display[key], atol=1e-12) if raw[key] is not None else None
            assert (raw[key] is None) == (display[key] is None)
        if raw['force_tool_N'] is None:
            assert display['force_tool_N'] is None
        else:
            np.testing.assert_allclose(np.asarray(raw['force_tool_N'])[[0, 2]], np.asarray(display['force_tool_N'])[[0, 2]], atol=1e-12)
            assert display['force_tool_N'][1] == corrected[i]
    source_frame = DatasetEditor(str(SOURCE)).episode_data[SOURCE_EPISODE]
    output_frame = loaded.episode_data[0]
    for key in ('observation.state', 'action', 'observation.joint_current_amps', 'observation.gripper_torque_nm', 'timestamp'):
        np.testing.assert_array_equal(np.asarray(source_frame[key].tolist()), np.asarray(output_frame[key].tolist()))
    original_videos = editor._orig_video_files[SOURCE_EPISODE]
    for name, path in loaded._orig_video_files[0].items():
        assert sha(Path(path)) == sha(Path(original_videos[name]))
    assert before == inventory(SOURCE)

    presentation = copy.deepcopy(original)
    presentation['episode_index'] = 0
    presentation['frames'] = shown['frames']
    presentation['metadata'] = shown['metadata']
    document(STAGING / 'presentation/force_original.json', original)
    document(STAGING / 'presentation/force_show.json', presentation)
    report = {
        'version': 'piper_tool_fy_presentation_edit_v1', 'complete': True, 'display_only': True,
        'source_dataset': str(SOURCE), 'source_episode_index': SOURCE_EPISODE,
        'output_repo_id': 'stapler/press_the_stapler_paper_show', 'output_episode_index': 0,
        'frames': 323, 'original_valid_force_frames': 152, 'source_sha256': before,
        'field': PRESENTATION_FY, 'raw_field': RAW_FY, 'edit_mask_field': PRESENTATION_EDITED,
        'valid_mask_field': FORCE_VALID, 'method': method,
        'verification': {'source_unchanged': True, 'physical_columns_unchanged': True,
                         'video_bytes_unchanged': True, 'current_and_residual_unchanged': True,
                         'base_force_unchanged': True, 'tool_Fx_Fz_unchanged': True,
                         'interior_Fy_unchanged': True, 'invalid_force_gaps_preserved': True},
    }
    document(STAGING / 'meta/presentation_edit.json', report)
    document(STAGING / 'presentation/source_info.json', json.loads((SOURCE / 'meta/info.json').read_text(encoding='utf-8')))
    (STAGING / 'PRESENTATION_README.md').write_text(
        '# 订书机 Ep 2 展示修订\n\n'
        '本数据集仅含原数据集 Ep 2，新编号为 Ep 0，共323帧。\n\n'
        '末端link6坐标系 Fy 的104–137、236–255帧为用户指定的展示修订；'
        '采用原曲线局部细节的有界变换生成近零波动，并与中间保留段平滑衔接。'
        '这是展示处理，未通过测力计证明这些帧的真实受力为零。\n\n'
        '原始估计、修订值、逐帧修订标记及有效性标记均已留存。'
        '原有无效区间保持为空缺；电流、关节、动作、夹爪、视频、基座系力及末端系Fx/Fz保留。\n\n'
        '在可视化编辑器中加载本目录，打开Ep 0，选择“末端三维力 / 末端坐标系”。'
        '页面会显示展示修订提示；若页面已打开，请Ctrl+F5刷新。\n\n'
        '详细方法、帧范围和校验见meta/presentation_edit.json。'
        'presentation/force_original.json保存原始曲线，force_show.json保存展示曲线。\n', encoding='utf-8')
    STAGING.rename(TARGET)
    print('SHOW_DATASET_COMPLETE', json.dumps({'path': str(TARGET), 'episodes': 1, 'frames': 323, 'method': method}), flush=True)


if __name__ == '__main__':
    main()
