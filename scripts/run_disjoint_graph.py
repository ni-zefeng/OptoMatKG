"""Recheck on prior query files after excluding overlap. Do not treat as human validation."""
import csv,json,os
from pathlib import Path
from time import perf_counter
import numpy as np
from scripts.live_graph_benchmark import build,retrieve,feature,driver,READ_ACCESS,CYPHER,OUT,system,matched_fields,canonical


def data(file):
    with (Path('tests/evaluation')/(file+'.jsonl')).open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def cohort():
    old=data('eval_combined_benchmark_2000')
    seen_doi={system(q['gold_sys_id'][0])[0] for q in old}
    seen_text={canonical(q['query']) for q in old}
    result=[]
    for file in ['eval_combined_benchmark_1000','eval_requirement_new','eval_inverse_design']:
        for n,q in enumerate(data(file)):
            if len(q['gold_sys_id'])!=1:
                continue
            key=system(q['gold_sys_id'][0])[0]
            t=canonical(q['query'])
            if key in seen_doi or t in seen_text:
                continue
            seen_text.add(t)
            seen_doi.add(key)
            result.append((file,n+1,q))
    return result


def main():
    print('pid',os.getpid(),flush=True)
    batch=cohort()
    t=perf_counter()
    cards,vocab,postings=build()
    print('build',perf_counter()-t,'queries',len(batch),flush=True)
    indexed={system(c['sys_id']) for c in cards}
    results=[]
    with driver() as d,d.session(database='test0915',default_access_mode=READ_ACCESS) as s:
        for rep in range(3):
            for j in np.random.default_rng(42+rep).permutation(len(batch)):
                file,n,q=batch[j]
                start=perf_counter()
                text=q['query']
                ix=retrieve(text,vocab,postings)
                ids=[cards[i]['sys_id'] for i in ix]
                base=np.log2(np.arange(1,len(ix)+1))
                raw=np.argsort(base,kind='stable')
                t1=perf_counter()
                local=np.array([sum(matched_fields(text,cards[i]['text'])) for i in ix])
                field=np.argsort(base-local,kind='stable')
                t2=perf_counter()
                records={r[0]:r[1:] for r in s.run(CYPHER,ids=ids).values()}
                phrase=' '+canonical(text)+' '
                bonus=np.array([sum(feature(phrase,records[k])[2:]) for k in ids])
                graph=np.argsort(base-local-.5*bonus,kind='stable')
                t3=perf_counter()
                target=system(q['gold_sys_id'][0])
                def rank(order):
                    return next((z for z,i in enumerate(order[:10],1) if system(ids[i])==target),0)
                results.append([file,n,rep,int(target in indexed),len(ix),rank(raw),rank(field),rank(graph),1000*(t1-start),1000*(t2-start),1000*(t3-start)])
    with (OUT/'supplementary_runs.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['file','line','repeat','indexed','pool','bm25','fields','graph','bm25_ms','fields_ms','graph_ms'])
        w.writerows(results)
    for file in sorted(set(r[0] for r in results)):
        a=np.array([r[3:] for r in results if r[0]==file and r[2]==0])
        print(file,len(a),a[:,0].sum(),(a[:,2:5]>0).sum(0),np.percentile(a[:,5:],50,axis=0))

if __name__=='__main__':
    main()
