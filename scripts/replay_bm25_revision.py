"""Exact BM25 on the same cards as E5. Only store postings for query terms."""
import csv
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from tests.evaluation.metrics import normalize_doi

def tokens(text):
    return re.findall(r'\w+', text.lower())

def main(indices=False, full=False):
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl', encoding='utf8') as f:
        data = [json.loads(line) for line in f]
    if not full:
        data=data[:500]
    vocab = {}
    queries = []
    for row in data:
        queries.append(sorted({vocab.setdefault(t,len(vocab)) for t in tokens(row['query'])}))
    docs, lengths, cols, offsets, freq = [], [], [], [0], []
    with Path('kg/embeddings/e5_index/meta.jsonl').open(encoding='utf8') as f:
        for line in f:
            card = json.loads(line)
            docs.append(normalize_doi(card['doi']))
            words = tokens(card['text'])
            lengths.append(len(words))
            counts = Counter(vocab[t] for t in words if t in vocab)
            cols.extend(counts)
            freq.extend(counts.values())
            offsets.append(len(cols))
    n = len(docs)
    x = csr_matrix((np.array(freq,dtype=float),cols,offsets),shape=(n,len(vocab)))
    df = np.bincount(x.indices,minlength=len(vocab))
    idf = np.log1p((n-df+.5)/(df+.5))
    norm = 1.2*(.25+.75*np.array(lengths)/np.mean(lengths))
    x.data *= 2.2*idf[x.indices]/(x.data+np.repeat(norm,np.diff(x.indptr)))
    postings=x.T.tocsr()
    output = 'bm25_indices' if indices else 'bm25_ranks'
    if full:
        output += '_2000'
    with open(f'revision/{output}.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['id','gold','top50'] + (['indices'] if indices else []))
        for row,keys in zip(data,queries):
            scores=postings[keys].sum(axis=0).A1
            threshold=np.partition(scores,-50)[-50]
            candidates=np.flatnonzero((scores>=threshold)&(scores>0))
            ix=candidates[np.argsort(-scores[candidates],kind='stable')[:50]]
            selected = [int(j) for j in ix if scores[j]>0]
            w.writerow([row['id'],json.dumps(list(map(normalize_doi,row['gold_doi']))),
                        json.dumps([docs[j] for j in selected])]
                       + ([json.dumps(selected)] if indices else []))

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--indices', action='store_true')
    parser.add_argument('--full', action='store_true')
    args=parser.parse_args()
    main(args.indices,args.full)
