from pair_design import *
import sys
sys.path[:0]=['.','.experiment_deps']
from kg.system_ranker import canonical,SHORT_TERMS
from collections import Counter
from math import log
import numpy as np,lightgbm as lgb
past=load(out/'cases.csv');out=Path('revision/evidence_rank');g=Path('revision/graph_v3');a=load(out/'cases.csv');rows=load(g/'queries.csv')
ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
excluded={doi(r['system']) for r in a+past}
ok=np.array([doi(s) not in excluded for s in ids])
features=np.load(g/'rerank_features.npz');x=features['x'];fused=np.load(g/'fusion.npy')[:,:500]
keep=features['keep']&ok[fused];y=np.array([int(r['fusion']) for r in rows])[:,None]==np.arange(1,501)
params=json.loads((g/'rerank_choice.json').read_text())['params'];original=lgb.Booster(model_file=str(g/'typed.txt'))
logdata={}
def make(s,ref=None):
 ix=np.array([r['split']==s for r in rows])&y.any(1)
 base=features['keep'][ix] if s=='train' else np.ones_like(y[ix])
 m=base&ok[fused[ix]]
 assert y[ix][m].sum()==ix.sum() and ok[fused[ix][m]].all()
 logdata[s]={'n':int(ix.sum()),'retained':int(m.sum()),'removed':int((base&~m).sum())}
 return lgb.Dataset(np.ascontiguousarray(x[ix][m]),label=y[ix][m].astype(int),group=m.sum(1).tolist(),reference=ref,feature_name=original.feature_name())
tr=make('train');model=lgb.train(params,tr,300,valid_sets=[make('validation',tr)],callbacks=[lgb.early_stopping(25,verbose=False)])
model.save_model(str(out/'excluded.txt'));logdata['rounds']=model.best_iteration
(out/'refit.json').write_text(json.dumps(logdata,indent=2));print(logdata,flush=True)
freq=Counter();docs=[]
for off in range(0,len(ids),10000):
 for line in gzip.open(g/f'edges_{off}.jsonl.gz','rt',encoding='utf8'):
  r=json.loads(line);assert ids[len(docs)]==r[0]
  doc=[(t,v) for t,group in enumerate(r[1:4]) for v in sorted({canonical(s) for s in group if s}) if len(v)>=3 or v in SHORT_TERMS]
  freq.update(doc);docs.append(doc)
qs=list(dict.fromkeys(r['query'] for r in a))
dense=np.load(out/'dense.npy');results=[]
for off in range(0,len(qs),20):
 d=np.load(out/f'pool_{off}.npz');pool=d['fusion'];z=np.zeros((*pool.shape,13),np.float32)
 for i,vals in enumerate(pool):
  aa={v:j for j,v in enumerate(dense[off+i],1)};b={v:j for j,v in enumerate(d['graph'][i],1) if v>=0}
  text=' '+canonical(qs[off+i])+' '
  for j,v in enumerate(vals):
   count=[0]*3;wt=[0.]*3
   for e in docs[v]:
    if ' '+e[1]+' ' in text:count[e[0]]+=1;wt[e[0]]+=log((len(ids)+1)/(freq[e]+1))
   p,r,m=wt
   z[i,j]=[j+1,aa.get(v,1001),b.get(v,1001),int(v in aa and v in b),*count,*wt,min(p,r),min(m,r),min(m,p)]
 def order(m):
  pred=m.predict(z.reshape(-1,13),num_threads=4).reshape(pool.shape)
  return np.take_along_axis(pool,np.argsort(-pred,axis=1,kind='stable'),axis=1)
 assert np.array_equal(order(original),d['ltr'])
 results.append(order(model))
np.save(out/'refit.npy',np.vstack(results))

