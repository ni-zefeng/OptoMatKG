import numpy as np,csv,json
from pathlib import Path
from scipy.stats import binomtest
from decimal import Decimal
from docx import Document
p=Path('revision/paired_fields')
def read(path):return list(csv.DictReader(open(path,encoding='utf-8-sig')))
rows=read(p/'cases.csv')
pv={r['system']:r for r in read('revision/raw_audit/solar.csv')}
ids=[json.loads(l)['sys_id'] for l in open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8')]
v=np.full((len(ids),2),np.nan);ev=np.zeros(len(ids),bool)
for i,s in enumerate(ids):
 if s in pv:v[i]=[float(pv[s][k]) for k in ['voc','jsc']];ev[i]=int(pv[s]['min_anchor'])==2
m=['OptoMatKG','Qwen3 + GTE']
cas={int(r['qid']):r for r in rows}
a=np.load(p/'top.npz');stats=[]
def score(arr,ix):
 b=np.array([[float(cas[k][t]) for t in ('vmin','jmin')] for k in ix])
 ok=(v[arr]>=b[:,None,:]).all(2)
 return ok.any(1),(ok&ev[arr]).any(1)
for variant in ['complete','no_material','no_process','performance_only']:
 ix=sorted(set(int(r['qid']) for r in rows if r['variant']==variant))
 for i,kind in enumerate(['bounds','localized']):
  x,y=[score(a[k][ix],ix)[i] for k in m]
  w,l=sum(x&~y),sum(y&~x)
  stats.append(dict(variant=variant,metric=kind,n=len(ix),opto=sum(x),gte=sum(y),wins=w,losses=l,p=binomtest(w,w+l).pvalue if w+l else 1))
def holm(t,k):
 high=0
 for i,z in enumerate(sorted(t,key=lambda z:z['p'])):
  high=max(high,min(1,z['p']*(len(t)-i)));z[k]=high
for i in range(2):holm(stats[i::2],'holm4')
holm(stats,'holm8')
for r in stats:print(*r.values())
with (p/'S11_evidence_tests.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
x=np.load('revision/evidence_rank/diagnostic_candidates.npz');assert np.array_equal(ix,x['qid'])
for k in m:
 assert np.array_equal(x[k][:,:10],a[k][ix])
 print(k,[(j,int(score(x[k][:,:j],ix)[1].sum())) for j in [10,50,100,500]])
pool=np.vstack([np.load(p/f'pool_{o}.npz')['ltr'] for o in range(0,len(cas),20)])[ix]
s=np.vstack([np.load(p/f'gte_{o}.npz')['scores'] for o in range(0,len(cas),20)])[ix,:500]
pure=np.take_along_axis(pool,np.argsort(-s,axis=1,kind='stable'),axis=1)
print('same dual pool GTE',score(pure[:,:10],ix)[1].sum())
for name in ['OptoMatKG','Section_3_Results_AIFS','Section32_experiments','Supporting_Information_AIFS','Section_3_3_Figure4']:
 t=Document('revision/paper/'+name+'.docx')
 print(name,[(q.text[:50]) for q in t.paragraphs if 'S10' in q.text or q.text.startswith(('Figure 4','Figure 5','Table S9','Table S11','Supplementary Note'))])
