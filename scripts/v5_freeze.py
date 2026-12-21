from scripts.holdout_features import rows,np,json,digest,ROOT
from pathlib import Path
import lightgbm as lgb
from scripts.check_revision_systems import system
out=Path('revision/gte_v5')
out.mkdir(exist_ok=True)
src=Path('revision/graph_v3')
assert not (out/'protocol.json').exists()
ix=np.array([i for i,q in enumerate(rows) if q['split']!='train'])
x=np.load(src/'rerank_features.npz')['x'][ix]
fused=np.load(src/'fusion.npy')[ix,:500]
cfg=json.loads((src/'rerank_choice.json').read_text())
assert digest(src/'typed.txt')==cfg['models']['typed']['sha']
m=lgb.Booster(model_file=str(src/'typed.txt'))
s=m.predict(x.reshape(-1,13),num_threads=4).reshape(len(ix),500)
order=np.argsort(-s,axis=1,kind='stable')
a=np.take_along_axis(fused,order,axis=1)
prev=np.load('revision/rerank_v4/pool.npz')
assert np.array_equal(a[:,:50],prev['cards']) and np.array_equal(ix,prev['ix'])
qwen=np.load('revision/dense_v3/qwen_last_ranks.npy')[ix,:500]
np.savez(out/'pool.npz',ix=ix,cards=a,qwen=qwen)
spec=dict(pool=digest(out/'pool.npz'),v3=digest(src/'typed.txt'),gte=digest(Path('revision/rerank_extra/gte_scores.npy')),depths=[50,100,200,500],weights=[0,.25,.5,.75,1.],seed=12162026,
   criterion='Maximize validation MRR@10 then Hit@10, then smaller depth then lower V3 weight. Weighted reciprocal ranks with offset 10. Primary contrast against Qwen-only retrieval with same GTE budget. Secondary against GTE alone in V3 pool. No BM25 in pipeline.')
(out/'protocol.json').write_text(json.dumps(spec,indent=2))
print(spec)
