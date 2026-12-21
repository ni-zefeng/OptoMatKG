from pathlib import Path
import csv,json,hashlib,collections
from decimal import Decimal as D
from itertools import groupby
from statistics import median
p=Path('revision/paper');a=Path('revision/raw_audit');o=Path('revision/cross_system');o.mkdir(exist_ok=True)
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def save(f,rows):
 with (o/f).open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
keys=['voc','jsc','ff','pce']
rows=read(p/'physics.csv');pairs=read(a/'solar.csv')
assert len(set(r['system'] for r in pairs))==len(pairs)==2365
assert {r['system'] for r in pairs if r['four_pass']}=={r['system'] for r in rows} and len(rows)==555
for r in rows:
 assert (abs(D(r['pce'])-D(r['voc'])*D(r['jsc'])*D(r['ff'])/100)>1)==bool(int(r['flag']))
tasks=[list(map(lambda x:D(str(x)),t['thresholds'])) for t in json.loads((p/'tasks.json').read_text())]
assert len(tasks)==24
original={int(r['task']):int(r['eligible']) for r in read(p/'screening.csv')}
more=sorted({(D(r['vmin']),D(r['jmin'])) for r in read(Path('revision/paired_fields/cases.csv')) if r['variant']=='performance_only'})
assert len(more)==331
output=[];events=[];overview=[];vectors=[];vecstats=[]
def experiment(tag,source,tasks):
 groups=collections.defaultdict(list)
 for r in source:groups[r['system'].rsplit('#sys',1)[0].lower()].append(r)
 if tag=='primary':assert len(groups)==243
 for d in sorted(set(map(len,tasks))):
  entries=[]
  for doi,records in groups.items():
   matrix=[tuple(D(r[k]) for k in keys[:d]) for r in records]
   best=tuple(map(max,zip(*matrix)))
   entries.append((doi,records,matrix,best))
   if len(matrix)>1 and tag!='thresholds331':
    vectors.append(dict(pool=tag,d=d,doi=doi,n=len(records),maxima=' / '.join(map(str,best)),joint_max=int(best in matrix),max_sources=' | '.join(','.join(r['system'].split('#')[-1] for r,x in zip(records,matrix) if x[i]==b) for i,b in enumerate(best))))
  if tag!='thresholds331':
   mm=[v for v in vectors if v['pool']==tag and v['d']==d]
   vecstats.append(dict(pool=tag,d=d,multi=len(mm),unsupported=sum(1-v['joint_max'] for v in mm)))
  for t,z in enumerate(tasks,1):
   if len(z)!=d:continue
   def meets(x):return all(x[i]>=z[i] for i in range(d))
   pub=joint=ns=multi=0
   for doi,records,matrix,best in entries:
    passed=sum(map(meets,matrix));agg=meets(best)
    assert agg==all(any(x[i]>=threshold for x in matrix) for i,threshold in enumerate(z))
    assert not passed or agg
    pub+=agg;ns+=passed;joint+=int(passed>0);multi+=int(agg and len(matrix)>1)
    if agg and not passed:
     assert d>=2 and len(matrix)>1
     events.append(dict(pool=tag,task=t,d=d,doi=doi,thresholds=' / '.join(map(str,z)),maxima=' / '.join(map(str,best)),contributors=' | '.join(','.join(r['system'].split('#')[-1] for r,x in zip(records,matrix) if x[i]>=b) for i,b in enumerate(z))))
   if tag=='primary':assert ns==original[t]
   output.append(dict(pool=tag,task=t,d=d,thresholds=' / '.join(map(str,z)),eligible_systems=ns,pub=pub,joint=joint,gap=pub-joint,multi_pub=multi,share=(pub-joint)/pub if pub else ''))
 for d in [0]+sorted(set(map(len,tasks))):
  sub=[z for z in output if z['pool']==tag and (not d or z['d']==d)]
  ev=[z for z in events if z['pool']==tag and (not d or z['d']==d)]
  pub=sum(z['pub'] for z in sub);joint=sum(z['joint'] for z in sub)
  assert len(ev)==pub-joint
  overview.append(dict(pool=tag,d=d,systems=len(source),dois=len(groups),multi=sum(len(g)>1 for g in groups.values()),tasks=len(sub),affected=sum(z['gap']>0 for z in sub),affected_doi=len(set(z['doi'] for z in ev)),pub=pub,joint=joint,gap=pub-joint,share=(pub-joint)/pub if pub else '',multi_pub=sum(z['multi_pub'] for z in sub)))
experiment('primary',rows,tasks)
experiment('residual_le_1',[r for r in rows if r['flag']=='0'],tasks)
experiment('two_metric_pool',pairs,[t for t in tasks if len(t)==2])
experiment('thresholds331',pairs,more)
experiment('localized_pair',[r for r in pairs if r['min_anchor']=='2'],[t for t in tasks if len(t)==2])
experiment('localized331',[r for r in pairs if r['min_anchor']=='2'],more)
case_dois={r['doi'] for r in events if r['pool']=='two_metric_pool' and r['task']==3}
save('pair_case_records.csv',[{k:r[k] for k in ['system','voc','jsc','voc_anchor','jsc_anchor','pair_pass']} for r in pairs if r['system'].rsplit('#sys',1)[0].lower() in case_dois])
for n,ds in [('overview',overview),('tasks',output),('events',events),('maxima',vectors),('vectors',vecstats)]:save(n+'.csv',ds)
cases=[]
for r in rows:
 if r['doi'].lower() in {t['doi'] for t in events if t['pool']=='primary'}:
  cases.append({k:r[k] for k in ['system',*keys,'error_pp','flag','anchors']})
save('case_records.csv',cases)
for x in overview:
 if x['pool']=='primary' or not x['d']:print(*x.values())
print(vecstats)
print('4 constraints',[(x['pub'],x['joint'],x['eligible_systems']) for x in output if x['pool']=='primary' and x['d']==4])
