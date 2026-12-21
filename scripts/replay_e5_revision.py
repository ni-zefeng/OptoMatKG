"""Offline E5 replay. Only query text is passed to the encoder."""
import os, json, csv, argparse
from pathlib import Path
import numpy as np
from kg.e5_retrieval import encode_e5_texts
from tests.evaluation.metrics import normalize_doi

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['e5','matsci'], default='e5')
    channel = parser.parse_args().model
    import torch
    torch.set_num_threads(min(6, os.cpu_count()))
    os.environ.update(E5_MODEL_ID=str(Path('e5-base-v2').resolve()), HF_HUB_OFFLINE='1')
    p = Path('kg/embeddings') / ('system_index' if channel=='matsci' else 'e5_index')
    if channel=='matsci':
        from kg.matreason_embedding import get_matreason_service
        encode=get_matreason_service().encode
    else:
        encode=lambda texts: encode_e5_texts(texts,prefix='query:')
    x = np.load(p/'embeddings.npy', mmap_mode='r')
    with (p/'meta.jsonl').open(encoding='utf8') as f:
        docs = [normalize_doi(json.loads(line)['doi']) for line in f]
    assert len(docs)==len(x)
    if channel=='matsci':
        with (p/'meta.jsonl').open(encoding='utf8') as f:
            probe = [json.loads(next(f))['text'] for _ in range(16)]
        print('Self cosine', (encode(probe)*x[:16]).sum(1),flush=True)
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl', encoding='utf8') as f:
        data = [json.loads(line) for line in f][:500]
    print(x.shape, len(set(docs)), flush=True)
    with open(f'revision/{channel}_ranks.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['id','gold','top50'])
        for i in range(0,len(data),32):
            batch=data[i:i+32]
            q=encode([r['query'] for r in batch])
            scores=q@x.T
            for r,s in zip(batch,scores):
                ix=np.argsort(-s,kind='stable')[:50]
                w.writerow([r['id'],json.dumps(list(map(normalize_doi,r['gold_doi']))),json.dumps([docs[j] for j in ix])])
            f.flush()
            print(i+len(batch),flush=True)

if __name__=='__main__':
    main()

