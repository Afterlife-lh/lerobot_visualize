"""Frame-accurate labels, source preservation, review identity and sidecar integration."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import app as web
import plug_alignment_labels as plug
from tests.test_success_labels import make_static_dataset, snapshot
from tests.test_force_control_crop_api import make_dataset


def make_motion_dataset(root: Path) -> None:
    make_static_dataset(root, lengths=(260,))
    path = root/'data/chunk-000/episode_000000.parquet'
    frame = pd.read_parquet(path)
    q = np.tile([0,90,-70,0,50,0,33.], (260,1))
    q[20:60,0] = np.arange(40)*.4
    q[60:,0] = 16
    q[100:140,1] = 90+np.arange(40)*.4
    q[140:,1] = 106
    q[160:190,1] = 106+np.arange(30)*.4
    q[190:,1] = 118
    q[190:,6] = 60
    q[210:250,0] = 16-np.arange(40)*.4
    q[250:,0] = 0
    frame['observation.state'] = [row.astype(np.float32) for row in q]
    frame['action'] = [row.astype(np.float32) for row in q]
    frame['success'] = [np.array([i>=250],dtype=np.float32) for i in range(260)]
    frame.to_parquet(path,index=False)
    info_path=root/'meta/info.json'
    info=json.loads(info_path.read_text(encoding='utf-8'))
    info['features']['success']={'dtype':'float32','shape':[1],'names':['success']}
    info_path.write_text(json.dumps(info),encoding='utf-8')


class PlugLabelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        self.source=self.base/'source'
        make_motion_dataset(self.source)
        self.client=web.app.test_client()
        self.body={'input_path':str(self.source),'output_path':str(self.base/'output'),
                   'add_plug_labels':True,'skip_video_stats':True}

    def preview(self) -> dict:
        result=self.client.post('/api/batch_tools/preview',json=self.body)
        self.assertEqual(result.status_code,200,result.json)
        return result.json['plan']

    def export(self) -> dict:
        plan=self.preview()
        result=self.client.post('/api/batch_tools/run',json={**self.body,'plug_labels_preview_token':plan['plug_labels']['preview_token']})
        self.assertEqual(result.status_code,200,result.json)
        return result.json

    def test_preview_midpoint_earliest_pause_release_and_read_only(self) -> None:
        before=snapshot(self.source)
        labels=self.preview()['plug_labels']
        row=labels['episodes'][0]
        selected=next(r for r in row['candidates'] if r['id']==row['selected_candidate_id'])
        self.assertTrue(60<=row['start_frame']<100)
        self.assertEqual(row['start_frame'],(selected['start_frame']+selected['end_frame'])//2)
        self.assertEqual(row['release_frame'],190)
        self.assertEqual(row['positive_frames'],190-row['start_frame']+1)
        self.assertEqual(before,snapshot(self.source))
        self.assertFalse((self.base/'output').exists())

    def test_inclusive_export_and_success_column_untouched(self) -> None:
        before=snapshot(self.source)
        self.body['plug_labels_overrides']={'0':{'start_frame':40,'release_frame':80,'confirmed':True}}
        data=self.export()
        output=self.base/'output'
        frame=pd.read_parquet(output/'data/chunk-000/episode_000000.parquet')
        np.testing.assert_array_equal(np.stack(frame[plug.FIELD]).ravel(),[0]*40+[1]*41+[0]*179)
        original=pd.read_parquet(self.source/'data/chunk-000/episode_000000.parquet')
        np.testing.assert_array_equal(np.stack(frame['success']),np.stack(original['success']))
        self.assertEqual(np.stack(frame['action']).shape,(260,7))
        info=json.loads((output/'meta/info.json').read_text())
        stats=json.loads((output/'meta/stats.json').read_text())
        self.assertEqual(info['features'][plug.FIELD],plug.FEATURE)
        self.assertAlmostEqual(stats[plug.FIELD]['mean'][0],41/260)
        manifest=json.loads((output/'meta/plug_alignment_labels.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertTrue(manifest['episodes'][0]['confirmed'])
        self.assertTrue(data['result']['plug_labels']['complete'])
        self.assertEqual(before,snapshot(self.source))

    def test_crop_maps_original_positive_frames_to_output(self) -> None:
        self.body.update(trim_static_edges=True,motion_threshold=1)
        self.body['plug_labels_overrides']={'0':{'start_frame':40,'release_frame':80}}
        plan=self.preview()
        deleted=set(plan['static_trims'][0]['delete_frames'])
        kept=[i for i in range(260) if i not in deleted]
        self.export()
        frame=pd.read_parquet(self.base/'output/data/chunk-000/episode_000000.parquet')
        np.testing.assert_array_equal(np.stack(frame[plug.FIELD]).ravel(),[int(40<=i<=80) for i in kept])
        np.testing.assert_array_equal(frame['frame_index'],np.arange(len(kept)))
        np.testing.assert_allclose(frame['timestamp'],np.arange(len(kept))/30,atol=1e-6)

    def test_missing_release_blocks_export_until_explicit_zero(self) -> None:
        path=self.source/'data/chunk-000/episode_000000.parquet'
        frame=pd.read_parquet(path)
        for key in ['action','observation.state']:
            q=np.stack(frame[key]);q[:,6]=33;frame[key]=list(q)
        frame.to_parquet(path,index=False)
        plan=self.preview()
        self.assertEqual(plan['plug_labels']['unresolved_episodes'],1)
        result=self.client.post('/api/batch_tools/run',json={**self.body,'plug_labels_preview_token':plan['plug_labels']['preview_token']})
        self.assertNotEqual(result.status_code,200)
        self.assertFalse((self.base/'output').exists())
        self.body['plug_labels_overrides']={'0':{'all_zero':True}}
        self.export()
        frame=pd.read_parquet(self.base/'output/data/chunk-000/episode_000000.parquet')
        self.assertEqual(np.stack(frame[plug.FIELD]).sum(),0)

    def test_transient_gripper_spike_is_not_release(self) -> None:
        g=np.full(100,33.)
        g[30]=50;g[70:]=45
        self.assertEqual(plug.release_frame(g,start=20,width=33,fps=30),70)

    def test_switching_candidate_uses_its_midpoint(self) -> None:
        row=self.preview()['plug_labels']['episodes'][0]
        later=next(c for c in row['candidates'] if c['start_frame']>100 and c['release_frame'] is not None)
        self.body['plug_labels_overrides']={'0':{'candidate_id':later['id']}}
        chosen=self.preview()['plug_labels']['episodes'][0]
        self.assertEqual(chosen['start_frame'],later['midpoint_frame'])

    def test_stale_preview_and_missing_preview_cannot_create_output(self) -> None:
        token=self.preview()['plug_labels']['preview_token']
        for body in [self.body,{**self.body,'plug_labels_preview_token':'wrong'},
                     {**self.body,'plug_labels_preview_token':token,'plug_labels_overrides':{'0':{'start_frame':40,'release_frame':80}}}]:
            result=self.client.post('/api/batch_tools/run',json=body)
            self.assertNotEqual(result.status_code,200)
            self.assertIn('预览',result.json['error'])
            self.assertFalse((self.base/'output').exists())

    def test_invalid_boundaries_and_override_types_rejected(self) -> None:
        for override in [{'start_frame':-1},{'start_frame':2.5},{'start_frame':True},
                         {'start_frame':100,'release_frame':90},{'release_frame':260},
                         {'candidate_id':'stale'},{'all_zero':'yes'},{'confirmed':1}]:
            result=self.client.post('/api/batch_tools/preview',json={**self.body,'plug_labels_overrides':{'0':override}})
            self.assertEqual(result.status_code,400,result.json)

    def test_dual_rate_auto_preserved_and_episode_renumbered(self) -> None:
        source=self.base/'dual'
        make_dataset(source)
        self.body.update(input_path=str(source),plug_labels_overrides={str(ep):{'start_frame':2,'release_frame':5} for ep in (2,5)})
        data=self.export()
        self.assertTrue(data['result']['force_control_crop']['complete'])
        for ep in (0,1):
            frame=pd.read_parquet(self.base/f'output/data/chunk-000/episode_{ep:06d}.parquet')
            np.testing.assert_array_equal(np.stack(frame[plug.FIELD]).ravel(),[0,0,1,1,1,1,0,0])
        self.assertTrue((self.base/'output/force_control_source').is_dir())

    def test_existing_or_nested_output_is_preserved(self) -> None:
        for target in [self.source,self.source/'nested',self.base]:
            self.body['output_path']=str(target)
            before=snapshot(self.source)
            token=self.preview()['plug_labels']['preview_token']
            result=self.client.post('/api/batch_tools/run',json={**self.body,'plug_labels_preview_token':token})
            self.assertNotEqual(result.status_code,200)
            self.assertEqual(before,snapshot(self.source))

    def test_video_endpoint_does_not_change_loaded_editor(self) -> None:
        sentinel=web._editor
        result=self.client.get('/api/batch_tools/plug_video',query_string={'input_path':str(self.source),'episode_index':0,'camera':'../../app.py'})
        self.assertEqual(result.status_code,404)
        self.assertIs(web._editor,sentinel)

    def test_curve_endpoint_has_positive_bounds(self) -> None:
        result=self.client.post('/api/batch_tools/episode_curve',json={**self.body,'episode_index':0})
        self.assertEqual(result.status_code,200,result.json)
        self.assertEqual(result.json['curve']['plug_end'],190)


if __name__=='__main__':
    unittest.main()
