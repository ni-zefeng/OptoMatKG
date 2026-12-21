from scripts.rank_v2_depth import *
from scripts.live_graph_benchmark import build
engine=Reranker()
index=build()
def readcsv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
old={(r['split'],r['id']):int(r['lambdamart']) for r in readcsv(ROOT/'ranks.csv') if r['depth']=='500'}
data=readcsv(OUT/'depth500_queries.csv')
assert len(data)==957 and all(old[r['split'],r['id']]==int(r['card']) for r in data)
queries={(r['split'],r['id']):r['query'] for r in rows}
tests=[]
for split in ['new','retrospective','legacy_extra']:
    for r in [d for d in data if d['split']==split][:3]:
        query=queries[split,r['id']]
        result=engine.retrieve(query,index)
        assert [d['system'] for d in result]==json.loads(r['all_top10'])
        tests.append(dict(split=split,id=r['id'],query=query,results=result))
assert engine.retrieve('',index)==[]
(OUT/'checks.json').write_text(json.dumps(dict(old_rank_matches=len(data),empty_query=True,examples=tests),indent=2))
print('passed')
