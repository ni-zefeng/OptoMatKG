"""Conditional reranking stress test. Preserve original pools and BM25 ranks."""
import json
import re
import numpy as np
from scripts.run_system_ablation import OUT, read, system
from kg.system_ranker import rank_systems, ALIASES, expand_query

def abbreviate(text):
    for label,abbr in ALIASES.items():
        text=re.sub(r'\b'+label.replace(' ',r'[- ]+')+r'\b',abbr,text,flags=re.I)
    return text


def main():
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        queries={q['id']:q for q in map(json.loads,f)}
    rows=read('bm25_indices_2000.csv')
    needed={i for r in rows for i in json.loads(r['indices'])}
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        meta={i:json.loads(line) for i,line in enumerate(f) if i in needed}
    summary={'columns':['bm25','original','short','expanded']}
    for label,group in [('first500',rows[:500]),('later1500',rows[500:])]:
        outcomes=[]
        for r in group:
            q=queries[r['id']]
            text=q['query']
            alt=abbreviate(text)
            if alt==text:
                continue
            cards=[meta[i] for i in json.loads(r['indices'])]
            target=system(q['gold_sys_id'][0])
            def hit(indices):
                return any(system(cards[i]['sys_id'])==target for i in indices)
            outcomes.append([hit(range(min(10,len(cards)))),
                hit(rank_systems(text,cards,cap=None)),hit(rank_systems(alt,cards,cap=None)),
                hit(rank_systems(expand_query(alt),cards,cap=None))])
        values=np.array(outcomes,dtype=int)
        summary[label]=dict(n=len(values),hits=values.sum(0).tolist(),
                            lost=int(sum(values[:,1]>values[:,2])),gained=int(sum(values[:,1]<values[:,2])))
    print(summary)
    (OUT/'abbreviation_stress.json').write_text(json.dumps(summary,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
