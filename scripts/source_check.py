from pathlib import Path
from kg.doi_normalize import normalize_study_doi
import sys,json,gzip,random,hashlib,collections
src=Path('revision/graph_v3')
spec=json.loads((src/'source.json').read_text())
meta=Path('kg/embeddings/e5_index/meta.jsonl')
assert hashlib.sha256(meta.read_bytes()).hexdigest()==spec['meta']
index={}
for line in meta.open(encoding='utf8'):
    r=json.loads(line)
    index[r['sys_id'].lower()]=r['text'].split('|')[1].strip()
dois={k.rsplit('#',1)[0] for k in index}
folders=[{normalize_study_doi(f.stem).lower():f for f in Path(d).glob('*.json')} for d in sys.argv[1:]]
sample=random.Random(20261217).sample(sorted(dois.intersection(*folders)),500)
mats={}
chosen=set(sample)
for f,h in spec['files'].items():
    assert hashlib.sha256((src/f).read_bytes()).hexdigest()==h
    with gzip.open(src/f,'rt',encoding='utf8') as fp:
        for line in fp:
            row=json.loads(line)
            if row[0].lower().rsplit('#',1)[0] in chosen:mats[row[0].lower()]={s.strip().lower() for s in row[3] if s}
results=[]
for path,folder in zip(sys.argv[1:],folders):
    c=collections.Counter()
    c.update(files=len(folder),matching_dois=len(dois.intersection(folder)),missing=len(dois-set(folder)),extra=len(set(folder)-dois))
    for doi in sample:
        try:v=json.loads(folder[doi].read_text(encoding='utf-8-sig'))['content']
        except Exception:c['read_error']+=1;continue
        c[type(v).__name__]+=1
        if not isinstance(v,dict):continue
        systems=v.get('structured_output',{}).get('investigated_systems')
        if not isinstance(systems,list):continue
        c['schema']+=1
        for j,s in enumerate(systems):
            if not isinstance(s,dict):continue
            key=doi+'#sys'+str(j)
            c['systems']+=1
            if key not in index:continue
            c['id_match']+=1
            c['name_match']+=index[key] in [s.get('original_system_name'),s.get('system_name')]
            raw={str(m.get('material_name') or '').strip().lower() for m in s.get('components') or [] if isinstance(m,dict)}-{''}
            c['material_both']+=bool(raw and mats.get(key))
            c['material_overlap']+=bool(raw & mats.get(key,set()))
    results.append(dict(path=path,**c))
print(results,len(mats),len(dois))
Path('revision/source_check.json').write_text(json.dumps(dict(results=results,db=spec['database'],sample_systems=len(mats),doi_total=len(dois),sample=sample),indent=2,ensure_ascii=False),encoding='utf8')
