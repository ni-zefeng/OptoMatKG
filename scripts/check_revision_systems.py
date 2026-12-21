"""Check whether the representative card is the benchmark system for a DOI hit."""
import csv
import json
from pathlib import Path
from collections import Counter
from tests.evaluation.metrics import normalize_doi

OUT=Path('revision')


def read(name):
    with (OUT/name).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def system(raw):
    doi,tag=raw.rsplit('#',1)
    return normalize_doi(doi),tag.lower()


def main():
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        queries={q['id']:q for q in map(json.loads,f)}
    rows=read('bm25_indices.csv')
    ids={i for r in rows for i in json.loads(r['indices'])}
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        cards={i:json.loads(line) for i,line in enumerate(f) if i in ids}
    extra={r['id']:json.loads(r['top50']) for r in read('e5_ranks.csv')}
    counts=Counter()
    diagnostic=[]
    for r in rows:
        q=queries[r['id']]
        target,=q['gold_sys_id']
        gold,=json.loads(r['gold'])
        assert system(target)[0]==gold
        ix=json.loads(r['indices'])
        docs=json.loads(r['top50'])
        assert docs==[normalize_doi(cards[i]['doi']) for i in ix]
        counts['n']+=1
        counts['e5_pool_hit']+=gold in extra[r['id']]
        counts['union_pool_hit']+=gold in docs or gold in extra[r['id']]
        counts['bm25_pool_hit']+=gold in docs
        exact=[i for i in ix if system(cards[i]['sys_id'])==system(target)]
        counts['bm25_exact_card_anywhere']+=bool(exact)
        if gold not in docs:
            continue
        first=ix[docs.index(gold)]
        selected=cards[first]
        same=system(selected['sys_id'])==system(target)
        counts['representative_exact']+=same
        counts['exact_lost_by_dedup']+=bool(exact) and not same
        rank=list(dict.fromkeys(docs)).index(gold)+1
        counts['bm25_doi_top10']+=rank<=10
        counts['bm25_exact_top10']+=rank<=10 and same
        diagnostic.append([r['id'],rank,target,selected['sys_id'],int(same),int(bool(exact))])
    with (OUT/'system_check.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','bm25_rank','target','representative','exact','any_exact_in_pool'])
        w.writerows(diagnostic)
    print(counts)
    (OUT/'system_check.json').write_text(json.dumps(counts,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
