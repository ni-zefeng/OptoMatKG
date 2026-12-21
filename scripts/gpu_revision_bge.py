"""Reuse the first 25k archived BGE pairs, score all remaining pairs locally."""
import csv,json,hashlib
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification

OUT=Path('revision')


@torch.inference_mode()
def main():
    raw=(OUT/'query_manifest.json').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    queries=json.loads(raw)
    ix=np.array([r[4] for r in queries])
    assert ix.shape==(2157,50)
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        cards=[json.loads(line)['text'] for line in f]
    scores=np.full(ix.shape,np.nan,dtype=np.float32)
    lookup={r[1]:j for j,r in enumerate(queries[:500])}
    for filename in ['bge_scores.csv','bge_remaining.csv']:
        with (OUT/filename).open(encoding='utf8',newline='') as f:
            for row in csv.DictReader(f):
                j=lookup[row['id']]
                k=queries[j][4].index(int(row['index']))
                scores[j,k]=float(row['logit'])
    assert np.isfinite(scores[:500]).all()
    path=OUT/'bge_full.npz'
    seconds=0
    if path.exists():
        prior=np.load(path)
        assert str(prior['digest'])==digest
        scores=prior['scores']
        seconds=float(prior['seconds'])
    remaining=[(int(j),int(k)) for j,k in zip(*np.where(np.isnan(scores)))]
    remaining.sort(key=lambda pair:len(queries[pair[0]][2])+len(cards[ix[pair]]))
    print('pending',len(remaining),flush=True)
    if not remaining:
        return
    name='bge-reranker-v2-m3'
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(name,local_files_only=True).eval().half().cuda()
    start=perf_counter()
    for offset in range(0,len(remaining),8):
        group=remaining[offset:offset+8]
        x=tok([queries[j][2] for j,k in group],[cards[ix[pair]] for pair in group],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
        values=model(**x).logits.flatten().float().cpu().numpy()
        assert np.isfinite(values).all()
        for key,value in zip(group,values):
            scores[key]=value
        if offset%4096==0 or offset+8>=len(remaining):
            tmp=OUT/'bge_full.next.npz'
            elapsed=seconds+perf_counter()-start
            np.savez(tmp,scores=scores,digest=digest,seconds=elapsed)
            tmp.replace(path)
            print(np.isfinite(scores).sum(),round(elapsed,1),torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':
    main()
