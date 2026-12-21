from scripts.science_audit import *
from itertools import product
def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
tests=[]
def check(k,s,expected):
    q=QUERIES[k]
    got=vote(parse(s,q['property']),q)
    assert got==expected,(k,s,got,expected)
    tests.append(dict(rule=k,input=s,expected=expected,actual=got))
S,V,U='satisfied','violated','incomparable'
for k,n,units in [('current',1,{'A':9,'mA':6,'µA':3,'nA':0,'pA':-3}),('time',10,{'s':9,'ms':6,'μs':3,'ns':0,'ps':-3}),('wavelength',1550,{'m':9,'mm':6,'um':3,'nm':0})]:
    for unit,power in units.items():
        for i in [1,2,3,4,5,6,7,8,9,10,11,12,15,17,20,30,50,100]:
            val=D(i*n)/10
            expected=S if (i==10 if k=='wavelength' else i<10) else V
            check(k,f'{val}e{-power} {unit}',expected)
            check(k,f'{val} × 10^{ -power} {unit}',expected)
for k,s,e in [('time','<10 ns',S),('time','≤10 ns',U),('time','10–20 ns',V),('time','9-10 ns',U),('time','1 min',V),('current','< 1 nA',S),('current','≥1 nA',V),('current','0.1-0.9 nA',S),('current','0.3 nA, 5 nA',U),('current','1',U),('current','-1 nA',U),('current','1 nA/cm2',U),('current_1V','0.3 nA at -1 V',U),('current_1V','0.3 nA at 1000 mV',S),('current_1V','0.3 nA',U),('wavelength','1.55 µm',S),('wavelength','1500–1600 nm',U),('wavelength','>1550 nm',V)]:
    check(k,s,e)
save('unit_tests.csv',tests)
print('tests',len(tests))
changes=read('changes.csv')
assert len(changes)==21
for r in changes:
    raw=json.loads(r['spans'])[0].partition(':')[2].strip()
    expected=S if raw in ['6.03 x 10^-10 A at 0 V','10^-11 A','10^-10 A'] else V
    assert r['after']==expected
pairs=defaultdict(dict)
for r in read('decisions.csv'):
    if r['rule']!='current_1V':pairs[r['system']][r['rule']]=r
joint=[]
for a,b in combinations(['current','time','wavelength'],2):
    for col in ['before','after']:
        available=[v for v in pairs.values() if a in v and b in v]
        decided=[v for v in available if v[a][col] in [S,V] and v[b][col] in [S,V]]
        joint.append(dict(pair=a+'+'+b,version=col,available=len(available),decided=len(decided),both_sat=sum(v[a][col]==v[b][col]==S for v in decided)))
print(joint)
save('joint.csv',joint)
docs=defaultdict(list)
for line in Path('kg/embeddings/e5_index/meta.jsonl').open(encoding='utf8'):
    c=json.loads(line)
    fields={}
    for part in c['text'].split('|'):
        k,_,v=part.strip().partition(':')
        if k in ['materials','structures','processes'] and v.strip():fields[k]=' '.join(v.casefold().split())
    docs[c['doi'].strip().lower()].append((c['sys_id'],fields))
summary=[]
for a,b in combinations(['materials','processes','structures'],2):
    n=Counter()
    for doi,rows in docs.items():
        if not doi or any(s.split('#')[0].lower()!=doi for s,d in rows):continue
        valid=[(d[a],d[b]) for s,d in rows if a in d and b in d]
        if len(valid)<2:continue
        flat=len(set(u for u,v in valid))*len(set(v for u,v in valid))
        n['papers']+=1
        n['flat']+=flat
        n['same']+=len(set(valid))
        n['affected']+=int(flat>len(set(valid)))
    summary.append(dict(fields=a+'+'+b,**n,unsupported=n['flat']-n['same']))
print(summary)
save('complete_pairs.csv',summary)
