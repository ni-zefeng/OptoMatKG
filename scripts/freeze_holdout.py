"""Freeze the evaluation before fitting or examining any test retrieval scores."""
import json,random,hashlib,re
from pathlib import Path
from collections import Counter
from kg.system_ranker import canonical
from scripts.check_revision_systems import system

ROOT=Path('revision/holdout_v1')
META=Path('kg/embeddings/e5_index/meta.jsonl')
def fields(text):
    result={}
    for part in text.split('|'):
        name,sep,raw=part.strip().partition(':')
        if sep and name in ('materials','processes','performance','structures'):
            result[name]=raw.strip()
    return result


def terms(s):
    return [t for raw in re.split('[,;]',s) if 2<=len(t:=raw.partition(':')[0].strip())<=72
            and re.search('[a-zA-Z]',t) and not re.search(r'10\.\d{4,}|#sys|https?://|not specified|unknown|not reported',t,re.I)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT/'lock.json').exists()
    rng=random.Random(12162026)
    old=json.loads(Path('revision/query_manifest.json').read_text(encoding='utf8'))
    blocked={system(r[3])[0] for r in old}
    texts={canonical(r[2]) for r in old}
    assert len(blocked)==len(old)
    count=Counter(canonical(r[2]) for r in old)
    sets={k:[] for k in ['train','validation','retrospective','legacy_extra','new']}
    for group in ['first500','later1500']:
        rows=[dict(id=r[1],query=r[2],gold=r[3],source=group) for r in old if r[0]==group and count[canonical(r[2])]==1]
        rng.shuffle(rows)
        n=75 if group=='first500' else 225
        v=50 if group=='first500' else 150
        sets['retrospective']+=rows[:n]
        sets['validation']+=rows[n:n+v]
        sets['train']+=rows[n+v:]
    sets['legacy_extra']=[dict(id=r[0]+'_'+r[1],query=r[2],gold=r[3],source=r[0]) for r in old[2000:]]
    for file in Path('tests/evaluation').glob('eval*.jsonl'):
        for line in file.read_text(encoding='utf-8-sig').splitlines():
            if not line: continue
            r=json.loads(line)
            for g in r.get('gold_sys_id',[]):
                if '#sys' in g: blocked.add(system(g)[0])
            for doi in r.get('gold_doi',[]):blocked.add(doi.lower().replace('/',''))
    with META.open(encoding='utf8') as f:
        cards=[json.loads(l) for l in f]
    candidates={}
    for i,c in enumerate(cards):
        doi=system(c['sys_id'])[0]
        if doi in blocked:continue
        d=fields(c['text'])
        if all(terms(d.get(k,'')) for k in ('materials','performance','processes')):
            candidates.setdefault(doi,[]).append(i)
    order=sorted(candidates)
    rng.shuffle(order)
    for doi in order:
        c=cards[rng.choice(candidates[doi])]
        d=fields(c['text'])
        mat,perf,proc=[rng.choice(terms(d[k])) for k in ('materials','performance','processes')]
        num=len(sets['new'])
        if num%2==0:
            text=f'Which study reports {perf} for {mat} prepared using {proc}?'
            group='with_material'
        else:
            text=f'Find a device evaluated for {perf} following {proc}.'
            group='without_material'
        if canonical(text) in texts:continue
        texts.add(canonical(text))
        sets['new'].append(dict(id=f'N{num+1:04}',query=text,gold=c['sys_id'],source=group))
        if len(sets['new'])==500:break
    assert len(sets['new'])==500
    allrows=sum(sets.values(),[])
    assert len(allrows)==len({system(r['gold'])[0] for r in allrows})==len({canonical(r['query']) for r in allrows})
    files={}
    for k,data in sets.items():
        p=ROOT/(k+'.jsonl')
        p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data),encoding='utf8')
        files[p.name]=digest(p)
    protocol=dict(seed=12162026,eligible_dois=len(order),blocked_dois=len(blocked),sizes={k:len(v) for k,v in sets.items()},
        meta=digest(META),files=files,depths=[50,100,200,500,1000],main_depth=100,
        methods=['bm25','bigram','fields','joint','multi_field','two_view_rrf','lambdamart'],
        training='BM25 top 100. Exclude held-out positive DOIs from training negatives. Early stopping on validation only.',
        evaluation='One reference system per query. Stable top 10 cards. No publication cap. Treat all prior cohorts as retrospective. New cohort uses synthetic prompts built from 3 required fields.')
    (ROOT/'lock.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    print(protocol['sizes'],len(order))

if __name__=='__main__':main()
