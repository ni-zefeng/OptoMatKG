import json
import unittest
from pathlib import Path
from scripts.run_case_controls import classify,point
from scripts.live_graph_benchmark import feature
from scripts.score_revision_matrix import results,fuse
from scripts.paired_graph_checks import delta
from scripts.check_revision_systems import system
from kg.system_ranker import canonical
import numpy as np


class ExperimentProtocol(unittest.TestCase):
    def test_correct_metric(self):
        self.assertEqual(results([('doi','0'),('doi','1')],('doi','1')),[2,1,1])
        self.assertEqual(results([('doi','0')],('doi','1')),[0,1,1])
        self.assertEqual(fuse([1,2],[2,3])[0],2)

    def test_names_are_unique(self):
        self.assertEqual(feature(' dark current in gan ',[['Dark current','Dark current'],['GaN','Ga']]),[1,1])

    def test_joint_requires_operating_wavelength(self):
        c=dict(doi='10.1/a',sys_id='10.1/a#sys0',
               text='performance: Dark current: 3 pA, Response time: 49 ps, Detectivity: 6 × 10¹¹ Jones, Operating temperature: 300 K, Wavelength: 1550 nm')
        self.assertNotEqual(classify(c)[0]['joint'],'satisfied')
        c['text']=c['text'].replace('Wavelength','Operating wavelength')
        self.assertEqual(classify(c)[0]['joint'],'satisfied')
        c['text']=c['text'].replace('49 ps','50 ps')
        self.assertEqual(classify(c)[0]['joint'],'violated')
        self.assertIsNone(point('temperature','77–300 K'))
        self.assertIsNone(point('detectivity','~6e11 Jones'))

    def test_paired(self):
        result=delta(np.array([2,0,1]),np.array([0,3,1]),np.array(['a','b','b']))
        self.assertEqual((result['wins'],result['losses'],result['unique_queries']),(1,1,2))

    def test_disjoint_manifest(self):
        data=json.loads(Path('revision/query_manifest.json').read_text(encoding='utf8'))
        keys=[system(q[3])[0] for q in data]
        self.assertEqual(len(set(keys)),2157)
        normalized=[canonical(q[2]) for q in data]
        self.assertFalse(set(normalized[:2000]) & set(normalized[2000:]))
        self.assertEqual(len(set(normalized[2000:])),157)

    def test_reconcile_graph(self):
        d=json.loads(Path('revision/graph_census.json').read_text(encoding='utf8'))
        self.assertEqual(sum(d['labels'].values()),d['nodes'])
        self.assertEqual(sum(d['relations'].values()),d['edges'])
        self.assertEqual(d['edges']-3383867,d['relations']['DETERMINES']-44475+d['relations']['HAS_COMPONENT'])
        self.assertEqual(d['graph_only_ids']+d['index_only_ids'],0)
