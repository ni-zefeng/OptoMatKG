"""Live, read-only Neo4j experiment on the frozen 2,000-query workload."""
import csv
import json
from time import perf_counter
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from dotenv import dotenv_values
from neo4j import GraphDatabase, READ_ACCESS
from scripts.replay_bm25_revision import tokens
from scripts.check_revision_systems import OUT, read, system
from kg.system_ranker import canonical, matched_fields

CYPHER = """
UNWIND $ids AS id
MATCH (s:System {sysId:id})
RETURN s.sysId,
 [(s)-[:HAS_PERFORMANCE]->(p:Performance) | p.perfName],
 [(s)<-[:ACT_ON]-(p:Process) | p.procName],
 [(s)-[:CONSIST_OF]->(m:Material) | m.matName],
 [(s)-[:CONSIST_OF]->(:Material)-[:HAS_PROPERTY]->(p:Property) | p.propName],
 [(s)-[:HAS_PERFORMANCE]->(:Performance)-[:TESTED_BY]->(m:Measurement) | m.meaName],
 [(s)-[:CONSIST_OF]->(:Material)-[:HAS_STRUCTURE]->(t:Structure) | t.structName]
"""


def driver():
    e=dotenv_values('.env')
    return GraphDatabase.driver('bolt://127.0.0.1:7687',auth=(e['NEO4J_USER'],e['NEO4J_PASSWORD']),max_transaction_retry_time=0)


def build():
    vocab={}
    cards=[]
    lengths=[]
    cols,offsets,freq=[],[0],[]
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        for line in f:
            c=json.loads(line)
            cards.append(c)
            words=tokens(c['text'])
            lengths.append(len(words))
            counts=Counter(vocab.setdefault(t,len(vocab)) for t in words)
            cols.extend(counts)
            freq.extend(counts.values())
            offsets.append(len(cols))
    n=len(cards)
    x=csr_matrix((np.array(freq,dtype=float),cols,offsets),shape=(n,len(vocab)))
    df=np.bincount(x.indices,minlength=len(vocab))
    norm=1.2*(.25+.75*np.array(lengths)/np.mean(lengths))
    x.data*=2.2*np.log1p((n-df+.5)/(df+.5))[x.indices]/(x.data+np.repeat(norm,np.diff(x.indptr)))
    return cards,vocab,x.T.tocsr()


def retrieve(text,vocab,postings):
    keys=sorted({vocab[t] for t in tokens(text) if t in vocab})
    scores=postings[keys].sum(axis=0).A1
    cut=np.partition(scores,-50)[-50]
    pool=np.flatnonzero((scores>=cut)&(scores>0))
    return pool[np.argsort(-scores[pool],kind='stable')[:50]]


def feature(text,groups):
    labels=[{canonical(v) for v in group if v} for group in groups]
    return [sum(len(v)>=3 and ' '+v+' ' in text for v in group) for group in labels]


def main():
    start=perf_counter()
    cards,vocab,postings=build()
    build_seconds=perf_counter()-start
    print('index',len(cards),len(vocab),build_seconds,flush=True)
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        queries={r['id']:r for r in map(json.loads,f)}
    rows=read('bm25_indices_2000.csv')
    times=[]
    signals=[]
    plans=[]
    graph_ids=set()
    missing=set()
    with driver() as d,d.session(database='test0915',default_access_mode=READ_ACCESS) as session:
        for qn,row in enumerate(rows):
            q=queries[row['id']]
            text=q['query']
            t0=perf_counter()
            ix=retrieve(text,vocab,postings)
            ids=[cards[i]['sys_id'] for i in ix]
            t1=perf_counter()
            local=[sum(matched_fields(text,cards[i]['text'])) for i in ix]
            t2=perf_counter()
            records={r[0]:r[1:] for r in session.run(CYPHER,ids=ids).values()}
            t3=perf_counter()
            phrase=' '+canonical(text)+' '
            feats=np.array([feature(phrase,records.get(k,[[]]*6)) for k in ids])
            score=local+feats[:,2:].sum(1)*.5-np.log2(np.arange(1,len(ids)+1))
            ranking=np.argsort(-score,kind='stable')[:10]
            t4=perf_counter()
            times.append([1000*(b-a) for a,b in [(t0,t1),(t1,t2),(t2,t3),(t3,t4),(t0,t4)]])
            graph_ids.update(records)
            missing.update(set(ids)-records.keys())
            plans.append(ix.tolist()==json.loads(row['indices']))
            gold=system(q['gold_sys_id'][0])
            signals.append([[int(system(k)==gold),local[j],*feats[j].tolist()] for j,k in enumerate(ids)])
            if qn%250==0:
                print(qn,len(records),sum(plans),flush=True)
    np.savez_compressed(OUT/'graph_features.npz',x=np.array(signals),times=np.array(times),ids=[r['id'] for r in rows])
    stats=dict(index_seconds=build_seconds,unique_graph_ids=len(graph_ids),missing=len(missing),
               matched_pools=sum(plans),vocab=len(vocab),total=len(times))
    (OUT/'graph_run.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(stats)


if __name__=='__main__':
    main()
