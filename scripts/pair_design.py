from pathlib import Path
import json,csv,gzip,hashlib,random,re,collections
from decimal import Decimal as D
out=Path('revision/paired_fields')
def load(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def save(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def norm(t):return ' '.join(re.findall(r'\w+',t.casefold()))
def doi(s):return re.sub(r'^(?:doi:|https?://(?:dx\.)?doi.org/)','',s.split('#')[0].strip().lower()).replace('/','').replace(' ','')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta=Path('kg/embeddings/e5_index/meta.jsonl')
if __name__=='__main__':
 rng=random.Random(12162026)
 old=json.loads(Path('revision/query_manifest.json').read_text(encoding='utf8'))
 prev=load('revision/dense_v3/queries.csv')
 blocked={doi(r[3]) for r in old}|{doi(r['gold']) for r in prev}
 texts={norm(r[2]) for r in old}|{norm(r['query']) for r in prev}
 solar={r['system']:r for r in load('revision/raw_audit/solar.csv')}
 assert sha(meta)==json.loads(Path('revision/dense_v3/qwen.json').read_text())['meta']
 groups=collections.defaultdict(list);counts=collections.Counter()
 def valid(t):
  return t and 2<=len(t.strip())<=85 and t.isascii() and re.search('[a-zA-Z]',t) and not re.search(r'10\.\d{4}|#sys|https?:|unknown|not (?:specified|reported|given)|unspecified|\b(?:n/a|none|null|voc|jsc|pce|efficiency|voltage|current density)\b|%|\b(?:sys|study)\d+',t,re.I)
 def words(t):return set(norm(t).split())-set('in for to on from of and a the by with as at or via an'.split())
 profile={c['sys_id']:c['text'].split(' | processes: ')[-1].split(' | performance: ')[0] for c in map(json.loads,meta.open(encoding='utf8')) if c['sys_id'] in solar and ' | processes: ' in c['text']}
 for off in range(0,210619,10000):
  for j,l in enumerate(gzip.open(f'revision/graph_v3/edges_{off}.jsonl.gz','rt',encoding='utf8')):
   sid,perf,pro,mat,*_=json.loads(l)
   if sid not in solar or doi(sid) in blocked:continue
   graph_proc=bool(pro);pro=re.split('[,;]',profile.get(sid,''));r=solar[sid];v=D(r['voc']);a=D(r['jsc'])
   if not (D('.05')<=v<=4 and 1<=a<=100):continue
   counts['range']+=1
   mats=sorted({t.strip() for t in mat if valid(t) and words(t)})
   pr=sorted({t.strip() for t in pro if valid(t) and words(t) and norm(t) not in {'fabrication','preparation','fabrication methods','device fabrication','synthesis','processing','device preparation','fabrication process','method','methods'}})
   if not mats or not pr:continue
   counts['fields']+=1
   allmat=set().union(*(words(t) for t in mats))
   pr=[t for t in pr if not (words(t)&allmat) and not re.search(r'\b[A-Z][a-z]?[0-9]*[A-Z][a-z]?[0-9]*[A-Z0-9]',t)]
   if not pr:continue
   m=', '.join(rng.sample(mats,min(2,len(mats))));p=', '.join(rng.sample(pr,min(2,len(pr))))
   assert not words(m)&words(p)
   vl=(v//D('.05'))*D('.05');jl=int(a)
   clauses=[f'materials: {m}',f'processes: {p}',f'open circuit voltage at least {vl:.2f} V and short circuit current density at least {jl} mA/cm2']
   if words(m)&words(clauses[2]) or words(p)&words(clauses[2]):continue
   queries=[]
   for label,idx in [('complete','012'),('no_material','12'),('no_process','02'),('no_performance','01'),('performance_only','2')]:
    t='Find a photovoltaic system with '+'; '.join(clauses[int(i)] for i in idx)+'.'
    queries.append(dict(card=off+j,system=sid,variant=label,query=t,vmin=vl if '2' in idx else '',jmin=jl if '2' in idx else '',material=m,process=p,graph_proc=graph_proc))
   if any(norm(x['query']) in texts for x in queries):continue
   if any(words(m)&words(queries[k]['query']) for k in (1,4)) or any(words(p)&words(queries[k]['query']) for k in (2,4)):continue
   groups[doi(sid)].append(queries)
 print(counts,len(groups),flush=True)
 if len(groups)<500:quit()
 cases=[];seen={}
 for i,key in enumerate(rng.sample(sorted(groups),500)):
  for x in rng.choice(groups[key]):
   cases.append(dict(pair=i,qid=seen.setdefault(x['query'],len(seen)),**x))
 print(len(seen),collections.Counter(r['variant'] for r in {t['query']:t for t in cases}.values()))
 assert len(set(doi(t['system']) for t in cases)-blocked)==500
 ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
 assert all(ids[r['card']]==r['system'] for r in cases)
 save('cases.csv',cases)
 (out/'lock.json').write_text(json.dumps(dict(seed=12162026,eligible=len(groups),blocked=len(blocked),sha=sha(out/'cases.csv'),meta=sha(meta),unique=len(seen)),indent=2))

