from pathlib import Path
import csv,json,sys
sys.path.insert(0,'.experiment_deps')
import numpy as np, lightgbm as lgb
from scipy.stats import binomtest
g=Path('revision/graph_v3');v=Path('revision/gte_v5');out=Path('revision/section32_ablation');out.mkdir(exist_ok=True)
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def write(f,r):
 with (out/f).open('w',newline='',encoding='utf-8-sig') as h:
  w=csv.DictWriter(h,fieldnames=r[0]);w.writeheader();w.writerows(r)
rows=read(g/'queries.csv');ref=read(v/'queries.csv')
pool=np.load(v/'pool.npz');ix=pool['ix'];cards=pool['cards'];scores=np.load(v/'scores.npy')
def key(r):return r['split'],r['id'],r['gold']
assert [key(rows[i]) for i in ix]==list(map(key,ref))
def col(k,rs=rows):return np.array([int(r[k]) for r in rs])
sets=['new','retrospective','legacy_extra']
def hit(r,k=10):return (r>0)&(r<=k)
def rr(r):return hit(r)/np.maximum(1,r)
def mask(s,rs=rows):return np.array([r['split']==s for r in rs])
comp=[]
for s in sets:
 for k in (50,100,500):
  a,b,f=[hit(col(t)[mask(s)],k) for t in ['qwen','direct','fusion']]
  z=dict(split=s,k=k,n=len(a),dense=a.sum(),graph=b.sum(),union=(a|b).sum(),fusion=f.sum())
  for name,m in [('both',a&b),('dense_only',a&~b),('graph_only',~a&b),('neither',~a&~b)]:
   z[name]=m.sum();z[name+'_in_fusion']=(m&f).sum()
  z.update(union_lost=((a|b)&~f).sum(),gains_dense=(f&~a).sum(),losses_dense=(a&~f).sum())
  assert z['union']-z['union_lost']+z['neither_in_fusion']==z['fusion']
  comp.append(z)
  if k==500:print(z,flush=True)
write('overlap.csv',comp)
data=np.load(g/'rerank_features.npz');x=data['x'];keep=data['keep']
ids=np.load(g/'fusion.npy')[:,:500];y=col('fusion')[:,None]==np.arange(1,501)
assert np.array_equal(np.sort(ids[ix]),np.sort(cards))
assert np.array_equal(y[ix].any(1),col('selected',ref)>0)
def take(x,i):return np.take_along_axis(x,i,axis=1)
logits=take(scores,take(np.argsort(cards),np.argsort(np.argsort(ids[ix]))))
names='fusion_rank qwen_rank graph_rank overlap perf proc mat idf_perf idf_proc idf_mat perf_proc mat_proc mat_perf'.split()
params=json.loads((g/'rerank_choice.json').read_text())['params']
def dataset(s,cols,base=None):
 i=mask(s)&y.any(1);m=keep[i] if s=='train' else np.ones_like(y[i])
 assert y[i][m].sum()==i.sum()
 return lgb.Dataset(np.ascontiguousarray(x[i][m][:,cols]),label=y[i][m].astype(int),group=m.sum(1).tolist(),reference=base,feature_name=[names[j] for j in cols])
runs={'full':[],'no_ranks':[0,1,2],'no_overlap':[3],'no_counts':[4,5,6],'no_scores':[7,8,9],'no_interactions':[10,11,12],'no_typed':list(range(4,13)),'ranks_only':list(range(3,13)),'dense_rank_only': [0]+list(range(2,13))}
res=[];detail=[dict(split=r['split'],id=r['id'],**{k:rows[i][k] for k in ['qwen','direct','fusion']}) for i,r in zip(ix,ref)]
pos=np.arange(1,501)
w=json.loads((v/'choice.json').read_text())['weight'];assert w==.25
for tag,drop in runs.items():
 cols=[j for j in range(13) if j not in drop]
 tr=dataset('train',cols)
 model=lgb.train(params,tr,300,valid_sets=[dataset('validation',cols,tr)],callbacks=[lgb.early_stopping(25,verbose=False)])
 model.save_model(str(out/(tag+'.txt')))
 pred=model.predict(np.ascontiguousarray(x[ix].reshape(-1,13)[:,cols]),num_threads=4).reshape(-1,500)
 order=np.argsort(-pred,axis=1,kind='stable')
 if tag=='full':assert np.array_equal(take(ids[ix],order),cards)
 neural=np.argsort(np.argsort(-take(logits,order),axis=1,kind='stable'),axis=1)+1
 final=take(order,np.argsort(-((1-w)/(10+neural)+w/(10+pos)),axis=1,kind='stable'))
 for stage,o in [('LTR',order),('Final',final)]:
  r=take(y[ix],o)@pos
  if tag=='full':assert np.array_equal(r,col('v3' if stage=='LTR' else 'selected',ref))
  for d0,rank in zip(detail,r):d0[stage+'_'+tag]=rank
  for s in sets:
   m=mask(s,ref);a=col('v3' if stage=='LTR' else 'selected',ref)[m];b=r[m];diff=rr(a)-rr(b)
   boot=np.random.default_rng(12162026).integers(len(a),size=(10000,len(a)))
   lo,hi=np.quantile(diff[boot].mean(1),[.025,.975])
   win=(hit(a)&~hit(b)).sum();loss=(hit(b)&~hit(a)).sum()
   res.append(dict(stage=stage,split=s,model=tag,features=len(cols),rounds=model.best_iteration,n=len(b),hits=hit(b).sum(),hit10=hit(b).mean(),mrr=rr(b).mean(),delta_mrr=diff.mean(),lo=lo,hi=hi,wins=win,losses=loss))
 print(tag,model.best_iteration,flush=True)
 write('ablation.csv',res);write('query_ranks.csv',detail)

