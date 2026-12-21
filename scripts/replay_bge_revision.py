"""Score one representative card per DOI in the existing BM25 top 50."""
import argparse
import csv
import json
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def read(name):
    with open('revision/'+name+'.csv', encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--remaining',action='store_true')
    remaining=parser.parse_args().remaining
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(), flush=True)
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        queries={r['id']:r['query'] for r in map(json.loads,f)}
    rows=read('bm25_indices')
    assert len(rows)==500
    assert [{k:r[k] for k in ('id','gold','top50')} for r in rows]==read('bm25_ranks')
    needed={i for r in rows for i in json.loads(r['indices'])}
    with Path('kg/embeddings/e5_index/meta.jsonl').open(encoding='utf8') as f:
        cards={i:json.loads(line)['text'] for i,line in enumerate(f) if i in needed}
    pairs=[]
    for r in rows:
        seen=set()
        for doi,i in zip(json.loads(r['top50']),json.loads(r['indices'])):
            if (doi in seen) == remaining:
                pairs.append((r['id'],doi,i,queries[r['id']],cards[i]))
            seen.add(doi)
    assert pairs, "Empty scoring partition"
    model='bge-reranker-v2-m3'
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    net=AutoModelForSequenceClassification.from_pretrained(model,local_files_only=True).half().cuda().eval()
    pairs.sort(key=lambda t:len(t[3])+len(t[4]))
    print('pairs',len(pairs),flush=True)
    filename='bge_remaining' if remaining else 'bge_scores'
    with torch.inference_mode(),open(f'revision/{filename}.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['id','doi','index','logit'])
        batch_size=8 if remaining else 32
        for start in range(0,len(pairs),batch_size):
            chunk=pairs[start:start+batch_size]
            x=tokenizer([t[3] for t in chunk],[t[4] for t in chunk],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            scores=net(**x).logits.flatten().float()
            assert torch.isfinite(scores).all()
            for t,value in zip(chunk,scores.tolist()):
                w.writerow([*t[:3],value])
            if start%2048==0:
                f.flush()
                print(start,len(pairs),flush=True)


if __name__=='__main__':
    main()
