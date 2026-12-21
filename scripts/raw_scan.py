from pathlib import Path
from kg.doi_normalize import normalize_study_doi
import json,csv,re,gzip,hashlib,collections,os,time
from concurrent.futures import ThreadPoolExecutor
out=Path('revision/raw_audit')
out.mkdir(exist_ok=True)
src=Path(json.loads(Path('revision/source_check.json').read_text(encoding='utf8'))['results'][1]['path'])
def clean(v):return '' if v is None else str(v).strip()
def unpack(p):
    raw=p.read_bytes()
    doi=normalize_study_doi(p.stem)
    row=[p.name,doi,hashlib.sha256(raw).hexdigest()]
    try:
        obj=json.loads(raw)
        text=obj.get('query')
        text=text if isinstance(text,str) else ''
        block=obj['content']['structured_output']
        systems=block['investigated_systems']
        if not isinstance(systems,list):raise TypeError()
    except Exception as e:return row+[type(e).__name__,0,0,0,0],[],[]
    facts=[]
    keys=[]
    for i,s in enumerate(systems):
        sid=doi+'#sys'+str(i)
        if not isinstance(s,dict):continue
        metrics=s.get('performance_metrics') or []
        keys.append([sid,clean(s.get('original_system_name')),clean(s.get('system_name')),len(metrics) if isinstance(metrics,list) else -1])
        if not isinstance(metrics,list):continue
        for j,m in enumerate(metrics):
            if not isinstance(m,dict):m={'value_text':m}
            facts.append([sid,j]+[clean(m.get(k)) for k in ('name','value','unit','value_text','remark','source')])
    return row+['ok',len(text.strip()),int(doi.lower() in text.lower()),len(keys),len(facts)],keys,facts
if __name__=='__main__':
    files=sorted(src.glob('*.json'))
    start=time.time()
    with ThreadPoolExecutor(6) as pool:
        for off in range(0,len(files),1000):
            dest=out/f'part_{off:05}.gz'
            if dest.exists():continue
            temp=dest.with_suffix('.tmp')
            with gzip.open(temp,'wt',encoding='utf8',compresslevel=1) as f:
                for r in pool.map(unpack,files[off:off+1000]):f.write(json.dumps(r,ensure_ascii=False)+'\n')
            temp.replace(dest)
            if off%5000==0:print(off,round(time.time()-start,1))
