from scripts.holdout_features import META,ROOT,lock,rows,digest,json,np,canonical,system,SHORT_TERMS
from scripts.live_graph_benchmark import driver,READ_ACCESS,CYPHER
from pathlib import Path
import gzip
out=Path('revision/graph_v3')
out.mkdir(exist_ok=True)
ids=[json.loads(l)['sys_id'] for l in META.open(encoding='utf8')]
def chunks():
    for i in range(0,len(ids),10000):
        yield out/f'edges_{i}.jsonl.gz',ids[i:i+10000]
def records():
    for file,batch in chunks():
        with gzip.open(file,'rt',encoding='utf8') as f:
            for k,l in zip(batch,f,strict=True):
                r=json.loads(l)
                assert k==r[0]
                yield r[1:]
if __name__=='__main__':
    with driver() as d,d.session(database='test0915',default_access_mode=READ_ACCESS) as s:
        assert s.run('MATCH (s:System) RETURN count(s)').single()[0]==len(ids)==len(set(ids))
        for file,batch in chunks():
            if file.exists():continue
            temp=file.with_suffix('.tmp')
            with gzip.open(temp,'wt',encoding='utf8',compresslevel=2) as f:
                for j in range(0,len(batch),500):
                    part=batch[j:j+500]
                    data=s.run(CYPHER,ids=part).values()
                    m={r[0]:r for r in data}
                    assert len(m)==len(data)==len(part)
                    for k in part:f.write(json.dumps(m[k],ensure_ascii=False)+'\n')
            temp.replace(file)
            print(file,flush=True)
    (out/'source.json').write_text(json.dumps(dict(database='test0915',query=CYPHER,meta=digest(META),files={f.name:digest(f) for f,_ in chunks()}),indent=2))
