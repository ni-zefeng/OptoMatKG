"""Freeze all BM25 card indices for paired neural baselines."""
from scripts.run_disjoint_graph import data,cohort,build,retrieve
from scripts.live_graph_benchmark import OUT,read
import json


def main():
    cases=data('eval_combined_benchmark_2000')
    frozen=read('bm25_indices_2000.csv')
    cards,vocab,postings=build()
    rows=[]
    for q,row in zip(cases,frozen):
        assert q['id']==row['id']
        rows.append(['first500' if len(rows)<500 else 'later1500',q['id'],q['query'],q['gold_sys_id'][0],json.loads(row['indices'])])
    for file,n,q in cohort():
        rows.append([file,str(n),q['query'],q['gold_sys_id'][0],retrieve(q['query'],vocab,postings).tolist()])
    assert len(rows)==2157
    (OUT/'query_manifest.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')

if __name__=='__main__':
    main()
