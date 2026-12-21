from pathlib import Path
import csv
root=Path('revision')
def read(p):return list(csv.DictReader((root/p).open(encoding='utf-8-sig')))
rows=[r for r in read('dense_v3/queries.csv') if r['split']!='train']
models=['e5','qwen_last','bge-small-en-v1.5','all-MiniLM-L6-v2']
for k in models[2:]:
 rr=read('fig3_dense/'+k+'.csv')
 assert len(rr)==len(rows)
 for r,b in zip(rows,rr):
  assert all(r[m]==b[m] for m in ['split','id','gold'])
  r[k]=b['rank']
assert len(set((r['split'],r['id']) for r in rows))==1157
with (root/'fig3_dense/ranks_v4.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['split','id']+models,extrasaction='ignore');w.writeheader();w.writerows(rows)
