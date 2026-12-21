"""Verify dense retrieval results, compare E5 and Qwen, archive small artifacts."""
from pathlib import Path
import csv,json,hashlib,zipfile
import numpy as np
from scipy.stats import binomtest
out=Path('revision/dense_v3')
def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
records=read('queries.csv')
assert len(records)==2632 and 'qwen_last' in records[0]
rank=np.load(out/'qwen_last_ranks.npy')
assert rank.shape==(len(records),1000)
assert np.all(np.diff(np.sort(rank,axis=1),axis=1)>0)
chunks=[]
for i in range(0,210619,10000):
    x=np.load(out/f'qwen_cards_{i}.npz')['last'].astype('f')
    assert x.shape==(min(10000,210619-i),1024) and np.isfinite(x).all()
    chunks.append(x)
x=np.vstack(chunks)
del chunks
x/=np.linalg.norm(x,axis=1,keepdims=True)
q=np.load(out/'qwen_queries_0.npz')['last'].astype('f')
assert q.shape==(2632,1024) and np.isfinite(q).all()
q/=np.linalg.norm(q,axis=1,keepdims=True)
ix=np.linspace(0,len(q)-1,32,dtype=int)
scores=q[ix]@x.T
gap=(scores.max(1)-scores[np.arange(len(ix)),rank[ix,0]])
assert gap.max()<1e-4
print('maximum top1 score gap',gap.max())
comp=[]
for split in ['validation','new','retrospective','legacy_extra']:
    rs=[r for r in records if r['split']==split]
    for d in (10,100,500,1000):
        def hits(k):return np.array([0<int(r[k])<=d for r in rs])
        a,b=hits('qwen_last'),hits('e5')
        w,l=int(sum(a&~b)),int(sum(b&~a))
        comp.append(dict(split=split,depth=d,n=len(rs),qwen=sum(a),e5=sum(b),both=sum(a&b),qwen_only=w,e5_only=l,
                         neither=sum(~a&~b),p=binomtest(w,w+l).pvalue if w+l else 1))
with (out/'paired_e5.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=comp[0])
    writer.writeheader()
    writer.writerows(comp)
files=list(out.glob('*.csv'))+list(out.glob('*.json'))+list(Path('scripts').glob('dense_v3*.py'))+[Path('revision/holdout_v1/lock.json')]
if (out/'README.md').exists():files.append(out/'README.md')
with zipfile.ZipFile('revision/dense_v3_report.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('manifest.json',json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
with zipfile.ZipFile('revision/dense_v3_report.zip') as z:assert z.testzip() is None
