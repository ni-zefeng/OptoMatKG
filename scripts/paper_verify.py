from pathlib import Path
import csv,json
from decimal import Decimal as D
p=Path('revision/paper')
def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
a={r['system']:r for r in read(p/'derived.csv')}
assert len(a)==555
for r in a.values():
 e=D(r['voc'])*D(r['jsc'])*D(r['ff'])/100-D(r['pce'])
 assert abs(e-D(r['error_pp']))<D('0.000001') and (abs(e)>1)==bool(int(r['flag']))
tasks=json.loads((p/'tasks.json').read_text())
out=read(p/'screening.csv')
assert len(set((r['task'],r['model']) for r in out))==120
for i,t in enumerate(tasks,1):
 ok={k for k,r in a.items() if all(D(r[f])>=D(str(z)) for f,z in zip(['voc','jsc','ff','pce'],t['thresholds']))}
 for r in out:
  if int(r['task'])!=i:continue
  top=set(json.loads(r['top']))
  assert top<=a.keys() and len(top)==int(r['returned']) and len(ok)==int(r['eligible']) and len(ok&top)==int(r['hits'])
  if r['model']=='gte_filter':assert len(top)==min(10,len(ok))==len(ok&top)
q=read(p/'ranks.csv')
for m in read(p.parent/'gte_v5/metrics.csv'):
 if m['method'] not in q[0]:continue
 s=[int(r[m['method']]) for r in q if r['split']==m['split']]
 assert len(s)==int(m['n']) and sum(1<=r<=10 for r in s)==int(m['hits'])
 assert abs(sum(1/r for r in s if 1<=r<=10)/len(s)-float(m['mrr10']))<1e-8
print('verified',len(q),len(out),len(a))
