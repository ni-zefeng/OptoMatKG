"""Rebuild V4 token lengths exactly to isolate untruncated comparisons."""
from v4_score import *
pool=np.load(out/'pool.npz')
cases=rows()
queries=[cases[i]['query'] for i in pool['ix']]
cards=[c['text'] for c in read(meta,lock['meta'])]
lengths={}
for name in ['bge','qwen']:
    q=name=='qwen'
    folder=out/'Qwen3-Reranker-0.6B' if q else Path('bge-reranker-v2-m3')
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,padding_side='left' if q else 'right')
    overhead=sum(len(tok.encode(t,add_special_tokens=False)) for t in (prefix,suffix)) if q else 0
    values=[]
    for off in range(0,len(queries),50):
        pairs=[(queries[i],cards[j]) for i in range(off,min(off+50,len(queries))) for j in pool['cards'][i]]
        if q:seq=tok([f'<Instruct>: {task}\n<Query>: {u}\n<Document>: {d}' for u,d in pairs],add_special_tokens=False)['input_ids']
        else:seq=tok([u for u,d in pairs],[d for u,d in pairs])['input_ids']
        arr=np.array(list(map(len,seq)))+overhead
        assert sum(arr>512)==np.load(out/f'{name}_{off}.npz')['truncated']
        values.extend(arr)
    lengths[name]=np.array(values).reshape(-1,50)
    print(name,sum(lengths[name].max(1)<=512))
np.savez('revision/rerank_extra/lengths.npz',**lengths)
