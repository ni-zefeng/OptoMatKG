from pair_design import *
import numpy as np
g=Path('revision/graph_v3')
cases=load('revision/evidence_rank/cases.csv')
rows=load(g/'queries.csv');idx=np.array([r['split']=='train' and 1<=int(r['fusion'])<=500 for r in rows])
ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
trained={doi(ids[k]) for k in set(np.load(g/'fusion.npy')[idx,:500][np.load(g/'rerank_features.npz')['keep'][idx]])}
print(sum(doi(r['system']) in trained for r in cases))
print(len(set(doi(r['system']) for r in cases)),len(set((r['vmin'],r['jmin']) for r in cases)))
print(len(set(doi(r['system']) for r in cases)&set(doi(r['system']) for r in load('revision/paired_fields/cases.csv'))))
