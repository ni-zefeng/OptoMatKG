from pathlib import Path
import csv,numpy as np
root=Path('revision/fig3_dense')
def read(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
rows=[r for r in read('revision/dense_v3/queries.csv') if r['split']!='train']
res=[]
for k in ['e5','qwen_last','matbert_mean','matbert_cls','matbert_white','bge-small-en-v1.5','all-MiniLM-L6-v2']:
 if (root/(k+'.csv')).exists():
  rr=read(root/(k+'.csv'))
  assert len(rr)==len(rows)
  for r,b in zip(rows,rr):
   assert all(r[m]==b[m] for m in ['split','id','gold'])
   r[k]=b['rank']
 for split,n in zip(['validation','new','retrospective','legacy_extra'],[200,500,300,157]):
  x=np.array([int(r[k]) for r in rows if r['split']==split])
  assert len(x)==n
  hit=(x>0)&(x<=10)
  res.append(dict(model=k,split=split,n=n,hits10=hit.sum(),hit10=hit.mean(),mrr10=(hit/np.maximum(1,x)).mean(),recall500=((x>0)&(x<=500)).mean()))
  if split in ['validation','new']:print(k,split,hit.sum(),hit.mean())
with (root/'metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=res[0]);w.writeheader();w.writerows(res)
