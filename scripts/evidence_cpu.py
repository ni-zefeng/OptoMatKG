from pair_design import *
out=Path('revision/evidence_rank')
import sys,time
sys.path[:0]=['.','.experiment_deps']
import numpy as np,lightgbm as lgb
from kg.system_ranker import canonical,SHORT_TERMS
from math import log
from array import array
from collections import defaultdict,Counter
from scipy.sparse import csr_matrix
assert sha(out/'cases.csv')==json.loads((out/'lock.json').read_text())['sha']
qs=list(dict.fromkeys(r['query'] for r in load(out/'cases.csv')))
N=210619;g=Path('revision/graph_v3')
def top(s):
 cut=np.partition(s,-1000)[-1000];ix=np.flatnonzero((s>=cut)&(s>0));a=ix[np.argsort(-s[ix],kind='stable')[:1000]]
 return np.pad(a,(0,1000-len(a)),constant_values=-1)
def parts(w):return set(w)|{' '.join(p) for p in zip(w,w[1:])}
def main():
 post=defaultdict(lambda:array('i'));size=np.zeros(N,np.float32);docs=[]
 for off in range(0,N,10000):
  for l in gzip.open(g/f'edges_{off}.jsonl.gz','rt',encoding='utf8'):
   row=json.loads(l);j=len(docs);words=set();doc=[]
   for t,group in enumerate(row[1:4]):
    for label in sorted({canonical(s) for s in group if s}):
     if len(label)<3 and label not in SHORT_TERMS:continue
     post[t,label].append(j);words.update(parts(label.split()));doc.append((t,label))
   docs.append(doc);size[j]=len(words)
   for s in words:post[6,s].append(j)
 assert len(docs)==N
 print('index ready',flush=True)
 def direct(q):
  words=canonical(q).split();labels=sorted({' '.join(words[i:j]) for i in range(len(words)) for j in range(i+1,len(words)+1)})
  f=np.zeros((4,N),np.float32)
  for t in range(4):
   for e in labels if t<3 else sorted(parts(words)):
    a=post.get((t if t<3 else 6,e))
    if a:f[t,np.frombuffer(a,dtype=np.int32)]+=log((N+1)/(1+len(a)))
  p,r,m,h=f
  return top(p+r+m+np.minimum(p,r)+.5*(h/(1+size/50)**.5))
 old=np.load(g/'graph.npz')['direct'];orig=load(g/'queries.csv')
 for k in (0,100,2000):assert np.array_equal(direct(orig[k]['query']),old[k])
 while not (out/'dense.npy').exists():time.sleep(2)
 dense=np.load(out/'dense.npy')
 model=lgb.Booster(model_file=str(g/'typed.txt'))
 def features(q,a,b):
  b=b[b>=0];u,inv=np.unique(np.r_[a,b],return_inverse=True)
  sc=np.bincount(inv,weights=np.r_[1/(60+np.arange(1,len(a)+1)),2/(60+np.arange(1,len(b)+1))])
  pool=u[np.argsort(-sc,kind='stable')[:500]]
  qa={v:i for i,v in enumerate(a,1)};gb={v:i for i,v in enumerate(b,1)}
  z=np.zeros((500,13),np.float32);text=' '+canonical(q)+' '
  for j,v in enumerate(pool):
   cnt=[0]*3;wt=[0.]*3
   for e in docs[v]:
    if ' '+e[1]+' ' in text:cnt[e[0]]+=1;wt[e[0]]+=log((N+1)/(1+len(post[e])))
   p,r,m=wt
   z[j]=[j+1,qa.get(v,1001),gb.get(v,1001),int(v in qa and v in gb),*cnt,*wt,min(p,r),min(m,r),min(m,p)]
  return pool,z
 oldx=np.load(g/'rerank_features.npz')['x'];olda=np.load('revision/dense_v3/qwen_last_ranks.npy')
 for k in (0,100,2000):assert np.array_equal(features(orig[k]['query'],olda[k],old[k])[1],oldx[k])
 for off in range(0,len(qs),20):
  file=out/f'pool_{off}.npz'
  if file.exists():continue
  b=np.array([direct(q) for q in qs[off:off+20]])
  pool,z=map(np.array,zip(*(features(q,a,h) for q,a,h in zip(qs[off:off+20],dense[off:off+20],b))))
  pred=model.predict(z.reshape(-1,13),num_threads=4).reshape(-1,500)
  lt=np.take_along_axis(pool,np.argsort(-pred,axis=1,kind='stable'),axis=1)
  tmp=file.with_suffix('.tmp.npz');np.savez(tmp,graph=b,fusion=pool,ltr=lt);tmp.replace(file)
  if off%400==0:print('pool',off,flush=True)
def bm():
 tokens=lambda t:re.findall(r'\w+',t.lower())
 vocab={s:i for i,s in enumerate(sorted({s for q in qs for s in tokens(q)}))}
 cols=[];freq=[];offsets=[0];lengths=[]
 for line in meta.open(encoding='utf8'):
  w=tokens(json.loads(line)['text']);lengths.append(len(w))
  c=Counter(vocab[t] for t in w if t in vocab);cols.extend(c);freq.extend(c.values());offsets.append(len(cols))
 x=csr_matrix((np.array(freq,dtype=float),cols,offsets),shape=(N,len(vocab)))
 df=np.bincount(x.indices,minlength=len(vocab));norm=1.2*(.25+.75*np.array(lengths)/np.mean(lengths))
 x.data*=2.2*np.log1p((N-df+.5)/(df+.5))[x.indices]/(x.data+np.repeat(norm,np.diff(x.indptr)))
 x=x.T.tocsr();np.save(out/'bm25.npy',np.stack([top(x[sorted({vocab[t] for t in tokens(q)})].sum(axis=0).A1) for q in qs]))
main()

