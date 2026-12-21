from scripts.raw_scan import *
from itertools import groupby
import unicodedata
def normal(t):
    return ' '.join(unicodedata.normalize('NFKC',t).replace('−','-').split())
def worker(job):
    file,rs=job
    text=normal(json.loads((src/file).read_bytes())['query'])
    res=[]
    for r in rs:
        v=normal(r['value'])
        u=normal(r['unit'])
        label=normal(r['name']).lower()
        aliases={'open circuit voltage':['voc','v oc','v_oc','open-circuit voltage'],'short circuit current density':['jsc','j sc','j_sc','short-circuit current density'],'fill factor':['ff'],'power conversion efficiency':['pce']}
        best=0;snippet=''
        i=-1
        while True:
            i=text.find(v,i+1)
            if i<0:break
            if i and text[i-1] in '0123456789.+-':continue
            rest=text[i+len(v):i+len(v)+len(u)+3].lstrip()
            if not rest.startswith(u):continue
            if len(rest)>len(u) and rest[len(u)].isalnum():continue
            context=text[max(0,i-180):i+len(v)+len(u)+180]
            score=1
            for term in [label]+aliases.get(label,[]):
                if re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',context.lower()):
                    score=2;break
            if score>best:best=score;snippet=context
            if best==2:break
        res.append([r['system'],r['ordinal'],label,v,u,best,i if best==2 else '',snippet])
    return res
if __name__=='__main__':
    with (out/'usable.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['unit'] and re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',r['value'])]
    jobs=[(k,list(g)) for k,g in groupby(rows,lambda r:r['file'])]
    print(len(jobs),len(rows))
    with ThreadPoolExecutor(6) as pool,(out/'anchors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('system ordinal name value unit level offset context'.split())
        count=collections.Counter()
        for i,b in enumerate(pool.map(worker,jobs)):
            w.writerows([[str(v).replace(chr(0),' ') for v in row] for row in b])
            count.update(r[5] for r in b)
            if i%10000==0:print(i,count)
        print(count)

