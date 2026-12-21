"""Freeze validation and evaluation candidates before neural scoring."""
from scripts.holdout_features import rows,np,json,digest
from pathlib import Path
import lightgbm as lgb
fused=np.load('revision/graph_v3/fusion.npy')[:,:500]
x=np.load('revision/graph_v3/rerank_features.npz')['x']
names=range(x.shape[2])
src=Path('revision/graph_v3')
dest=Path('revision/rerank_v4')
assert not (dest/'protocol.json').exists()
ix=np.array([i for i,r in enumerate(rows) if r['split']!='train'])
cfg=json.loads((src/'rerank_choice.json').read_text())
assert cfg['selected']=='typed' and digest(src/'typed.txt')==cfg['models']['typed']['sha']
m=lgb.Booster(model_file=str(src/'typed.txt'))
s=m.predict(x[ix].reshape(-1,len(names)),num_threads=4).reshape(len(ix),500)
order=np.argsort(-s,axis=1,kind='stable')[:,:50]
a=np.take_along_axis(fused[ix],order,axis=1)
assert np.array_equal(a[:,:10],np.load(src/'selected_top10.npy')[ix])
assert len(ix)==1157 and all(len(set(v))==50 for v in a)
np.savez(dest/'pool.npz',ix=ix,cards=a)
protocol=dict(pool=digest(dest/'pool.npz'),model=digest(src/'typed.txt'),depth=50,n=len(ix),source='V3 typed top 50 from 500 fusion candidates',max_length=512,
    selection='Validation MRR@10 then Hit@10. Ties prefer first. Combine normalized reciprocal ranks 1/(10+rank).',
    weights=[1,0.75,0.5,0.25,0],seed=12162026)
(dest/'protocol.json').write_text(json.dumps(protocol,indent=2))
print(protocol)

