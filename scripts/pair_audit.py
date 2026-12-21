from pair_design import *
import numpy as np
rows=load(out/'cases.csv');assert len(rows)==2500
g=Path('revision/graph_v3')
ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
orig=load(g/'queries.csv');tr=np.array([r['split']=='train' and 1<=int(r['fusion'])<=500 for r in orig])
keep=np.load(g/'rerank_features.npz')['keep'][tr];neg=set(np.load(g/'fusion.npy')[tr,:500][keep])
prior={doi(ids[i]) for i in neg}
pv=load('revision/raw_audit/solar.csv')
ref={r['system']:r for r in pv}
values=np.array([[float(r['voc']),float(r['jsc'])] for r in pv])
a=[]
for r in rows[::5]:
 s=r['system'];v,j=float(r['vmin']),float(r['jmin'])
 assert s==ids[int(r['card'])] and v<=float(ref[s]['voc']) and j<=float(ref[s]['jsc'])
 a.append(dict(pair=r['pair'],system=s,previous_ltr_candidate=int(int(r['card']) in neg),previous_ltr_doi=int(doi(s) in prior),both_anchors=int(ref[s]['min_anchor'])==2,graph_proc=r['graph_proc'],n_compatible=int(((values[:,0]>=v)&(values[:,1]>=j)).sum())))
save('target_audit.csv',a)
print(len(neg),len(prior),sum(r['previous_ltr_candidate'] for r in a),sum(r['previous_ltr_doi'] for r in a),sum(r['both_anchors'] for r in a))
print(np.percentile([r['n_compatible'] for r in a],[0,25,50,75,100]))
print(sum(r['n_compatible']>1 for r in a))
print('gpu blocks',len(list(out.glob('gte_*.npz'))))
