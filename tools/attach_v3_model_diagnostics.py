"""Attach audited offline model diagnostics to the selected presentation dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from app import DatasetEditor

ROOT = Path('/home/lh/.cache/huggingface/lerobot/stapler/press_the_stapler_paper_show')
WORK = Path('/home/lh/stapler_show_20261114')


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main() -> None:
    source = WORK/'model_diagnostics'
    metadata = json.loads((source/'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('complete') is not True or metadata.get('frames') != 323:
        raise ValueError('Incomplete or unexpected model diagnostics')
    if metadata.get('display_fy_edit_used_as_model_input') is not False:
        raise ValueError('Presentation edits must not become model-input measurements')
    arrays = dict(np.load(source/'model_diagnostics.npz', allow_pickle=False))
    valid = arrays['diagnostic_valid'].astype(bool)
    assert valid.shape == (323,)
    for key in ('beta_latest', 'beta_window_mean', 'attention_mass'):
        assert arrays[key].shape == (323, 3)
        np.testing.assert_allclose(arrays[key][valid].sum(-1), 1, atol=1e-5)
    assert arrays['attention_history'].shape == (323, 3, 100)
    assert arrays['effective_valid'].shape == (323, 100, 3)
    features = {
        'beta_latest': arrays['beta_latest'], 'beta_window_mean': arrays['beta_window_mean'],
        'attention_mass': arrays['attention_mass'],
        'attention_history': arrays['attention_history'].reshape(323, 300),
        'attention_token_valid': arrays['effective_valid'].transpose(0, 2, 1).reshape(323, 300),
        'history_relative_time_s': arrays['relative_time_s'],
        'diag_valid': valid[:, None], 'checkpoint_step': np.full((323, 1), metadata['checkpoint_step']),
    }
    destination = ROOT/'presentation/model_diagnostics'
    if destination.exists():
        raise FileExistsError(destination)
    parquet = ROOT/'data/chunk-000/episode_000000.parquet'
    info_path = ROOT/'meta/info.json'
    before = pq.read_table(parquet)
    info = json.loads(info_path.read_text(encoding='utf-8'))
    if info['total_episodes'] != 1 or info['total_frames'] != 323:
        raise ValueError('Presentation dataset changed; review the episode mapping')
    for key in features:
        if 'observation.model.'+key in before.column_names:
            raise ValueError('Model diagnostic fields already exist')
    backup = WORK/'before_model_fields'
    backup.mkdir(exist_ok=False)
    protected = [p for folder in ('videos','dual_rate','force_control_source') for p in (ROOT/folder).rglob('*') if p.is_file()]
    protected_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in protected}
    names = ['meta/info.json','meta/stats.json','meta/episodes_stats.jsonl','data/chunk-000/episode_000000.parquet']
    for name in names:
        dst=backup/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    global_stats = json.loads((ROOT/'meta/stats.json').read_text(encoding='utf-8'))
    episode_stats = [json.loads(line) for line in (ROOT/'meta/episodes_stats.jsonl').read_text(encoding='utf-8').splitlines() if line]
    assert len(episode_stats)==1 and episode_stats[0]['episode_index']==0
    table = before
    for short, values in features.items():
        key='observation.model.'+short;values=np.asarray(values,dtype=np.float32)
        if values.ndim != 2 or len(values)!=323 or not np.isfinite(values).all():
            raise ValueError(f'Malformed diagnostic field: {key}')
        dimension=values.shape[1]
        column=pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1),type=pa.float32()),dimension)
        table=table.append_column(key,column)
        labels=['I_current','R_residual','F_force'] if dimension==3 else [f'{short}_{i}' for i in range(dimension)]
        info['features'][key]={'dtype':'float32','shape':[dimension],'names':labels,'offline_model_diagnostic':True}
        stats={name:fn(values.astype(np.float64),axis=0).tolist() for name,fn in (('mean',np.mean),('std',np.std),('min',np.min),('max',np.max))}
        stats['count']=[323]
        for q in (.01,.1,.5,.9,.99):stats[f'q{int(q*100):02d}']=np.quantile(values.astype(np.float64),q,axis=0).tolist()
        global_stats[key]=stats;episode_stats[0]['stats'][key]=stats
    info['model_diagnostics']={'schema':metadata['schema'],'complete':True,
        'metadata_path':'presentation/model_diagnostics/metadata.json','checkpoint_step':metadata['checkpoint_step'],
        'branch_order':metadata['branch_order'],'display_fy_edit_used_as_model_input':False}
    shutil.copytree(source,destination)
    temporary=parquet.with_suffix('.model_fields_tmp.parquet');pq.write_table(table,temporary,compression='zstd');temporary.replace(parquet)
    for path,value in ((ROOT/'meta/stats.json',global_stats),(info_path,info)):
        temporary=path.with_suffix('.model_fields_tmp.json');write_json(temporary,value);temporary.replace(path)
    stats_path=ROOT/'meta/episodes_stats.jsonl'
    temporary=stats_path.with_suffix('.model_fields_tmp.jsonl')
    temporary.write_text(''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in episode_stats),encoding='utf-8');temporary.replace(stats_path)
    assert pq.read_table(parquet,columns=before.column_names).equals(before)
    assert protected_hashes=={p.relative_to(ROOT).as_posix():digest(p) for p in protected}
    editor=DatasetEditor(str(ROOT));report=editor.check_integrity()
    assert report['error_count']==0 and report['warning_count']==0,report
    receipt={'complete':True,'frames':323,'diagnostic_valid_frames':int(valid.sum()),'new_fields':list(features),
        'all_existing_parquet_columns_unchanged':True,'video_and_physical_sidecar_hashes_unchanged':True,
        'integrity':{'error_count':report['error_count'],'warning_count':report['warning_count']},
        'diagnostics_metadata_sha256':digest(destination/'metadata.json')}
    write_json(WORK/'attachment_receipt.json',receipt)
    write_json(destination/'attachment_receipt.json',receipt)
    print('MODEL_DIAGNOSTICS_ATTACHED',json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
