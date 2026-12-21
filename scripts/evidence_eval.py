from pair_design import *
import sys
sys.path.insert(0,'.')
from kg.pv_evidence_rank import Record,MISSING,rerank
import numpy as np
from scipy.stats import binomtest
from collections import defaultdict
import pair_design
old=out
base=Path('revision/evidence_rank');pair_design.out=base
ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
idx={s:i for i,s in enumerate(ids)}
pv=load('revision/raw_audit/solar.csv')
records={idx[r['system']]:Record.from_row(r) for r in pv}
extra={idx[r['system']] for r in pv if r['ff'] and r['pce'] and r['ff_anchor']==r['pce_anchor']=='2'}
assert len(records)==2365 and sum(r.residual is not None for r in records.values())==555
stages=['base','numeric','text','physical']
methods=['Qwen3 + GTE','OptoMatKG']
summary=[];details=[];tests=[];audit=[];exact=[]
def take(x,i):return np.take_along_axis(x,i,axis=1)
def rank(x):return np.argsort(-x,axis=1,kind='stable')
def evaluate(path,label):
 assert sha(path/'cases.csv')==json.loads((path/'lock.json').read_text())['sha']
 cases=[r for r in load(path/'cases.csv') if r.get('variant','performance_only')=='performance_only']
 byqid={int(r['qid']):r for r in cases};queryids=sorted(byqid)
 pool={};batches={}
 dense=np.load(path/'dense.npy')
 for off in sorted({20*(k//20) for k in queryids}):
  lt=np.load(path/f'pool_{off}.npz')['ltr']
  z=np.load(path/f'gte_{off}.npz')['scores']
  assert z.shape==(len(lt),1000) and np.isfinite(z).all()
  a=dense[off:off+len(lt),:500]
  neural=np.argsort(rank(z[:,:500]),axis=1)+1
  batches[off]=[take(a,rank(z[:,500:])),take(lt,rank(.75/(10+neural)+.25/(10+np.arange(1,501))))]
  if path==base:
   clean=np.load(path/'refit.npy')[off:off+len(lt)]
   assert np.array_equal(np.sort(clean),np.sort(lt))
   order=take(np.argsort(lt),np.argsort(np.argsort(clean)))
   assert np.array_equal(take(lt,order),clean)
   nn=np.argsort(rank(take(z[:,:500],order)),axis=1)+1
   batches[off].append(take(clean,rank(.75/(10+nn)+.25/(10+np.arange(1,501)))))
 original=dict(np.load(old/'top.npz')) if path==old else {}
 results=defaultdict(list)
 packed={}
 for mi,m in enumerate(methods+(['OptoMatKG refit'] if path==base else [])):
  for q in queryids:
   row=byqid[q];v,j=D(row['vmin']),D(row['jmin'])
   c=batches[q//20*20][mi][q%20].tolist()
   packed.setdefault(m,[]).append(c)
   assert len(set(c))==500 and min(c)>=0
   if original:assert list(original[m][q])==c[:10]
   for stage in stages:
    ranking=rerank(c,records,v,j,stage)
    assert set(c)==set(ranking)
    pool[m,q,stage]=ranking[:10]
    flags=[]
    for k,i in enumerate(ranking[:10],1):
     r=records.get(i,MISSING);ok=r.status(v,j)=='pass';loc=ok and r.located
     flags.append([ok,loc,loc and r.physical=='consistent',loc and i in extra,i in extra,r.status(v,j)=='unknown'])
     if stage in ('base','physical'):
      audit.append(dict(split=label,method=m,stage=stage,qid=q,rank=k,original_rank=c.index(i)+1,system=ids[i],vmin=v,jmin=j,voc=r.voc,jsc=r.jsc,status=r.status(v,j),pair_located=r.located,physical=r.physical,residual_pp=r.residual,ff_pce_located=i in extra))
    f=np.array(flags)
    line=dict(split=label,method=m,stage=stage,qid=q,**dict(zip(['pass10','located10','consistent10','four_text10','aux10','unknown10'],f.sum(0).tolist())))
    details.append(line);results[m,stage].append(f)
  for stage in stages:
   hit=sum(int(t['card']) in pool[m,int(t['qid']),stage] for t in cases)
   f=np.array(results[m,stage]);assert f.shape==(len(queryids),10,6)
   z=dict(split=label,method=m,stage=stage,unique=len(queryids),targets=len(cases),source_hits=hit)
   for i,key in enumerate(['numeric','located','consistent','four_text','aux','unknown']):
    z[key]=int(f[:,:,i].any(1).sum());z[key+'_slots']=int(f[:,:,i].sum())
   summary.append(z);print(*list(z.values())[:6],z['numeric'],z['located'],z['consistent'],z['four_text'],z['aux'],z['located_slots'],flush=True)
 for m in methods:
  count=lambda stage,i:np.array(results[m,stage])[:,:,i].sum(1)
  assert (count('numeric',0)>=count('base',0)).all()
  assert (count('text',1)>=count('numeric',1)).all()
  assert (count('physical',2)>=count('text',2)).all()
  assert np.array_equal(count('text',1),count('physical',1))
  for stage in stages:
   for r in cases:exact.append(dict(split=label,method=m,stage=stage,qid=r['qid'],system=r['system'],source_hit=int(int(r['card']) in pool[m,int(r['qid']),stage])))
 np.savez_compressed(base/(label+'_candidates.npz'),qid=queryids,**packed)
 group=[]
 for ma,sa,mb,sb in [(methods[1],'physical',methods[1],'base'),(methods[1],'physical',methods[0],'physical'),(methods[1],'physical',methods[1],'text')]:
  for i,k in [(0,'numeric'),(1,'located'),(3,'four_text'),(4,'aux')]:
   a=np.array(results[ma,sa])[:,:,i].any(1);b=np.array(results[mb,sb])[:,:,i].any(1)
   w=int((a&~b).sum());l=int((~a&b).sum());d=(a.astype(int)-b)*100
   lo,hi=np.quantile(d[np.random.default_rng(20261218).integers(len(d),size=(10000,len(d)))].mean(1),[.025,.975])
   group.append(dict(split=label,model=ma,stage=sa,ref=mb,refstage=sb,metric=k,wins=w,losses=l,delta_pp=d.mean(),lo=lo,hi=hi,p=binomtest(w,w+l).pvalue if w+l else 1))
 adj=0
 for i,t in enumerate(sorted(group,key=lambda z:z['p'])):adj=max(adj,min(1,t['p']*(len(group)-i)));t['holm']=adj
 tests.extend(group)
evaluate(old,'diagnostic')
if '--pre' not in sys.argv:evaluate(base,'new')
for f,data in [('summary',summary),('details',details),('paired',tests),('shortlist_audit',audit),('source_hits',exact)]:
 save(f+'.csv',data)
