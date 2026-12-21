"""Read-only graph supplement to the locked Top100 experiment."""
import scripts.rank_v2_eval as ev
from scripts.live_graph_benchmark import driver,READ_ACCESS,CYPHER,feature
from scripts.rank_v2_graph import *
import sys
dest=Path('revision/neo100')
dest.mkdir(exist_ok=True)
ev.OUT=dest
ev.ids=[json.loads(l)['sys_id'] for l in META.open(encoding='utf8')]
x=candidates()
path=dest/'relations.npy'
if '--fetch' in sys.argv:
    assert not path.exists()
    ix=np.unique(x[:,:,1].astype(int))
    lookup={}
    with driver() as d,d.session(database='test0915',default_access_mode=READ_ACCESS) as s:
        for i in range(0,len(ix),500):
            batch=[ev.ids[j] for j in ix[i:i+500]]
            data=s.run(CYPHER,ids=batch).values()
            assert len(data)==len(batch) and set(r[0] for r in data)==set(batch)
            lookup.update({r[0]:r[1:] for r in data})
            if i%10000==0:print(i,len(ix),flush=True)
    a=np.array([[feature(' '+canonical(q['query'])+' ',lookup[ev.ids[int(j)]]) for j in g[:,1]] for q,g in zip(rows,x)],np.float32)
    np.save(path,a)
    (dest/'source.json').write_text(json.dumps(dict(database='test0915',systems=len(lookup),cypher=CYPHER,sha=digest(path),candidates=digest(ROOT/'features.npy'),matches=a.sum((0,1)).tolist()),indent=2))
else:
    config=json.loads((dest/'source.json').read_text())
    assert digest(path)==config['sha'] and digest(ROOT/'features.npy')==config['candidates']
    raw=np.load(path)
    v2=base+sum(blocks.values(),[])
    rel='neo_perf neo_proc neo_mat neo_property neo_measure neo_structure'.split()
    hits=raw>0
    aug=hits*np.log(101/(1+hits.sum(1,keepdims=True)))
    more=['local_'+k for k in rel]+['neo_types','both_hops']
    z=np.concatenate((x,np.load(OUT/'signals.npy'),raw,aug,hits.sum(2,keepdims=True),
        (hits[:,:,:3].any(2)&hits[:,:,3:].any(2))[:,:,None]),axis=2).astype(np.float32)
    ev.experiment('neo100',rows,z,v2+rel+more,dict(card=base,selected_offline=v2,
        one=v2+rel[:3],two=v2+rel[3:],offline_neo=v2+rel,weighted=v2+rel+more),'--test' in sys.argv)
