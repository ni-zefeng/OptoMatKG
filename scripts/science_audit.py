"""Offline card audit. Outputs are not PDF-grounded truth."""
from kg.card_screening import measurements,screen,quantity
from scripts.run_card_screening import QUERIES
from collections import Counter,defaultdict
from decimal import Decimal as D
from pathlib import Path
from itertools import combinations,product
import csv,json,re,hashlib,random
out=Path('revision/science_audit')
out.mkdir(exist_ok=True)
num=r'[+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?'
pat=re.compile(rf'(?P<op><=|>=|<|>|=)?\s*(?P<a>{num})(?:\s*(?:-|to)\s*(?P<b>{num}))?\s*(?P<u>[a-zA-Z]+)(?:\s*(?:at\s+|@\s*)(?P<v>[+-]?[\d]+(?:\.\d+)?)\s*(?P<vu>mV|V)(?:\s+bias)?)?(?:\s+measured under dark conditions)?',re.ASCII)
def parse(s,prop):
    s=s.replace('≤','<=').replace('≥','>=').translate(str.maketrans('µμ−–×','uu--x'))
    s=re.sub(r'(?<=\d)\s*[xX*]\s*10\s*\^\s*([+-]?\d+)',r'e\1',s)
    s=re.sub(r'(?<![\w.])10\^([+-]?\d+)',r'1e\1',s)
    m=pat.fullmatch(s)
    if not m or (m['op'] and m['b']):return
    unit={'sec':'s','secs':'s','seconds':'s','second':'s','min':'s','minutes':'s','minute':'s'}.get(m['u'],m['u'])
    scale=60 if m['u'] in ('min','minutes','minute') else 1
    try:
        a=quantity(prop,m['a'],unit)*scale
        b=quantity(prop,m['b'],unit)*scale if m['b'] else a
    except KeyError:return
    if b<a or a<0 or (a==0 and prop!='dark_current'):return
    bias=D(m['v'])/(1000 if m['vu']=='mV' else 1) if m['v'] else None
    return (m['op'] or ('range' if m['b'] else '='),a,b,bias)
def vote(z,q):
    if not z:return 'incomparable'
    op,a,b,v=z
    if 'conditions' in q and v!=q['conditions']['bias_V']:return 'incomparable'
    t=quantity(q['property'],q['value'],q['unit'])
    if op in ('<','<=') and a==0:return 'incomparable'
    lower=a if op not in ('<','<=') else D('-Infinity')
    upper=b if op not in ('>','>=') else D('Infinity')
    below=upper<t or (upper==t and op=='<')
    if q['operator']=='<':yes,no=below,lower>=t
    else:yes,no=lower==upper==t,below or lower>t or (lower==t and op=='>')
    return 'satisfied' if yes else 'violated' if no else 'incomparable'
def enhanced(rows,q,sysid):
    votes=set()
    for r in rows:
        if r['property']!=q['property']:continue
        if r['system']!=sysid or not r['doi'] or r['doi'].casefold()!=sysid.split('#')[0].casefold() or r['reason']=='possibly_truncated':return 'incomparable'
        if r['reason']=='point':
            a=quantity(r['property'],r['value'],r['unit'])
            z=('=',a,a,r['conditions'].get('bias_V'))
        else:z=parse(r['source_span'].partition(':')[2],r['property'])
        if not z:return 'incomparable'
        if 'conditions' in q and z[3]!=q['conditions']['bias_V']:continue
        votes.add(vote(z,q))
    if not votes or 'incomparable' in votes:return 'incomparable'
    return next(iter(votes)) if len(votes)==1 else 'conflict'
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def run():
    src=Path('kg/embeddings/e5_index/meta.jsonl')
    with open('revision/numeric_cards.csv',encoding='utf-8-sig') as f:old={int(r['index']):r for r in csv.DictReader(f)}
    papers=defaultdict(list)
    records=[]
    matched=set()
    for i,line in enumerate(src.open(encoding='utf8')):
        c=json.loads(line)
        sid=c['sys_id']
        parts={}
        for s in c['text'].split('|'):
            k,_,v=s.strip().partition(':')
            if k in ('materials','processes','structures') and v.strip():parts[k]=' '.join(v.casefold().split())
        papers[c['doi'].strip().lower()].append((sid,parts))
        rr=list(measurements(c))
        if not rr:continue
        matched.add(i)
        for name,q in QUERIES.items():
            before=screen(q,rr,sid)
            assert before==old[i][name]
            if before=='missing':continue
            after=enhanced(rr,q,sid)
            assert before not in ('satisfied','violated') or before==after
            spans=[r['source_span'] for r in rr if r['property']==q['property']]
            records.append(dict(index=i,doi=c['doi'],system=sid,rule=name,before=before,after=after,spans=json.dumps(spans,ensure_ascii=False)))
    assert matched==set(old)
    save('decisions.csv',records)
    new=[r for r in records if r['before']!=r['after']]
    save('changes.csv',new)
    summary=[]
    for name in QUERIES:
        a=[r for r in records if r['rule']==name]
        for col in ['before','after']:
            n=Counter(r[col] for r in a)
            dec=n['satisfied']+n['violated']
            summary.append(dict(rule=name,version=col,n=len(a),decided=dec,coverage=dec/len(a),sat=n['satisfied'],violated=n['violated'],unknown=len(a)-dec))
    save('coverage.csv',summary)
    pairs=[]
    totals=[]
    for k,l in combinations(['materials','processes','structures'],2):
        count=Counter()
        for doi,docs in papers.items():
            if len(docs)<2 or not doi or any(s.split('#')[0].lower()!=doi for s,d in docs):continue
            a={d[k]:s for s,d in docs if k in d}
            b={d[l]:s for s,d in docs if l in d}
            if not a or not b:continue
            actual={(d[k],d[l]) for s,d in docs if k in d and l in d}
            count['papers']+=1
            count['flat']+=len(a)*len(b)
            count['same']+=len(actual)
            if len(a)*len(b)>len(actual):
                count['affected']+=1
                u,v=next((u,v) for u,v in product(sorted(a),sorted(b)) if (u,v) not in actual)
                pairs.append(dict(doi=doi,field1=k,field2=l,system1=a[u],system2=b[v],value1=u,value2=v))
        totals.append(dict(fields=k+'+'+l,**count,unsupported=count['flat']-count['same']))
    save('pairs.csv',totals)
    save('examples.csv',pairs)
    (out/'meta.json').write_text(json.dumps(dict(cards=i+1,dois=len(papers),numeric=len(old),sha256=hashlib.sha256(src.read_bytes()).hexdigest()),indent=2))
    print(summary,totals)
if __name__=='__main__':run()
