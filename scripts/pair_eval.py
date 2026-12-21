from pair_design import *
import numpy as np,sys
from scipy.stats import binomtest
assert sha(out/'cases.csv')==json.loads((out/'lock.json').read_text())['sha']
cases=load(out/'cases.csv');variants=list(dict.fromkeys(r['variant'] for r in cases));n=len(set(r['qid'] for r in cases))
qid=np.array([int(r['qid']) for r in cases]);target=np.array([int(r['card']) for r in cases])
assert np.array_equal(target.reshape(-1,5),np.broadcast_to(target[::5,None],(500,5)))
assert all(r['variant']==variants[i%5] for i,r in enumerate(cases))
ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
pv={r['system']:r for r in load('revision/raw_audit/solar.csv')}
vals=np.full((len(ids)+1,2),np.nan);anchor=np.zeros(len(ids)+1,bool)
for j,s in enumerate(ids):
 if s in pv:
  r=pv[s];vals[j]=float(r['voc']),float(r['jsc']);anchor[j]=int(r['min_anchor'])==2
bounds=np.array([[float(r[k] or 'nan') for k in ('vmin','jmin')] for r in cases])
assert np.all((vals[target]>=bounds)|np.isnan(bounds))
def get(name):return np.vstack([np.load(out/f'pool_{off}.npz')[name] for off in range(0,n,20)])
def take(x,i):return np.take_along_axis(x,i,axis=1)
a=np.load(out/'dense.npy')[:,:500];lt=get('ltr');fusion=get('fusion')
assert np.array_equal(np.sort(lt),np.sort(fusion))
methods={'BM25':np.load(out/'bm25.npy')[:,:500],'Qwen3':a,'Graph':get('graph')[:,:500],'DC':fusion,'DC + LTR':lt}
partial='--pre' in sys.argv
if not partial:
 s=np.vstack([np.load(out/f'gte_{off}.npz')['scores'] for off in range(0,n,20)])
 assert s.shape==(n,1000) and np.isfinite(s).all()
 def rank(x):return np.argsort(-x,axis=1,kind='stable')
 nr=np.argsort(rank(s[:,:500]),axis=1)+1
 methods['Qwen3 + GTE']=take(a,rank(s[:,500:]))
 methods['OptoMatKG']=take(lt,rank(.75/(10+nr)+.25/(10+np.arange(1,501))))
 clean=np.load(out/'refit.npy')
 assert np.array_equal(np.sort(clean),np.sort(lt))
 remap=take(np.argsort(lt),np.argsort(np.argsort(clean)))
 assert np.array_equal(take(lt,remap),clean)
 nr=np.argsort(rank(take(s[:,:500],remap)),axis=1)+1
 methods['OptoMatKG refit']=take(clean,rank(.75/(10+nr)+.25/(10+np.arange(1,501))))
prefix='pre_' if partial else ''
result=[];detail=[];pair=[];strata=[];top={};numerical=[]
def boot(d):
 rng=np.random.default_rng(12162026)
 return np.quantile(np.concatenate([d[rng.integers(len(d),size=(500,len(d)))].mean(1) for j in range(20)]),[.025,.975])
def compare(m,b,v,h1,h0,r1,r0):
 w=int((h1&~h0).sum());l=int((h0&~h1).sum());d=(h1.astype(float)-h0)*100
 lo,hi=boot(d);pair.append(dict(method=m,reference=b,variant=v,wins=w,losses=l,delta_pp=d.mean(),lo=lo,hi=hi,delta_mrr=(r1-r0).mean(),p=binomtest(w,w+l).pvalue if w+l else 1))
store={}
for name,c in methods.items():
 assert c.shape==(n,500)
 x=c[qid];rank=(x==target[:,None])@np.arange(1,501)
 h=(rank>0)&(rank<=10);rr=h/np.maximum(rank,1)
 store[name]=h,rr
 short=x[:,:10];top[name]=c[:,:10]
 valid=np.isfinite(vals[short]).all(2);passed=valid&(vals[short]>=bounds[:,None,:]).all(2)
 for i,v in enumerate(variants):
  ix=np.arange(i,2500,5);r=rank[ix];keep=i!=3
  result.append(dict(method=name,variant=v,n=len(ix),unique=len(set(qid[ix])),hits=h[ix].sum(),hit10=h[ix].mean(),mrr10=rr[ix].mean(),recall100=((r>0)&(r<=100)).mean(),recall500=(r>0).mean(),numeric_any=passed[ix].any(1).mean() if keep else '',numeric_slots=passed[ix].mean() if keep else '',checkable_slots=valid[ix].mean() if keep else ''))
  if keep:
   uu=ix[np.unique(qid[ix],return_index=True)[1]]
   numerical.append(dict(method=name,variant=v,n_unique=len(uu),any_n=passed[uu].any(1).sum(),any_rate=passed[uu].any(1).mean(),pass_slots=passed[uu].sum(),fail_slots=(valid[uu]&~passed[uu]).sum(),unknown_slots=(~valid[uu]).sum(),anchor_any=(passed[uu]&anchor[short[uu]]).any(1).mean()))
  if name in ('OptoMatKG','OptoMatKG refit'):
   for proc in ['True','False']:
    g=np.array([j for j in ix if cases[j]['graph_proc']==proc]);strata.append(dict(method=name,graph_proc=proc,variant=v,n=len(g),hit10=h[g].mean(),mrr10=rr[g].mean(),recall500=(rank[g]>0).mean()))
   if i:compare(name,'complete',v,h[ix],h[::5],rr[ix],rr[::5])
   g0,t0=store['Qwen3 + GTE'];compare(name,'Qwen3 + GTE',v,h[ix],g0[ix],rr[ix],t0[ix])
 for j,r in enumerate(cases):
  detail.append(dict(pair=r['pair'],qid=r['qid'],variant=r['variant'],method=name,rank=int(rank[j]),checkable=int(valid[j].sum()) if r['vmin'] else '',satisfied=int(passed[j].sum()) if r['vmin'] else ''))
for model in ('OptoMatKG','OptoMatKG refit'):
 for ref in ['complete','Qwen3 + GTE']:
  gr=sorted([z for z in pair if z['reference']==ref and z['method']==model],key=lambda z:z['p']);adj=0
  for j,z in enumerate(gr):adj=max(adj,min(1,(len(gr)-j)*z['p']));z['holm']=adj
for file,r in [('metrics',result),('details',detail),('numeric',numerical),('paired',pair),('process_coverage',strata)]:
 if r:save(prefix+file+'.csv',r)
np.savez_compressed(out/(prefix+'top.npz'),**top)
for r in result:print(r['method'],r['variant'],r['hits'],round(r['recall500'],3),r['numeric_any'])
