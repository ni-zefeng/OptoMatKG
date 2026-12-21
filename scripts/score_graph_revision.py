"""Recompute paired diagnostic scores and check the saved per-paper confusion counts."""
import json
import csv
from pathlib import Path
from collections import Counter
from scipy.stats import binomtest
import numpy as np
from scripts.run_revision_noise import ranks, read, OUT


def comparison(a,b):
    d=(a>0).astype(int)-(b>0).astype(int)
    w=int(sum(d>0))
    l=int(sum(d<0))
    return dict(hits=int(sum(a>0)),mrr=float(((a>0)/a.clip(1)).mean()),wins=w,losses=l,
                p=binomtest(w,w+l).pvalue if w+l else 1.)


def graph():
    data=np.load(OUT/'graph_features.npz')
    prior=read('system_ablation.csv')
    assert [r['id'] for r in prior]==list(data['ids'])
    target,local,perf,proc,mat,prop,meas,struct=data['x'].transpose(2,0,1)
    timings=data['times']
    assoc=mat+prop+meas+struct
    modes={'raw':local*0,'local':local,'graph_fields':perf+proc,'material':local+.5*mat,
           'property':local+.5*prop,'measurement':local+.5*meas,'structure':local+.5*struct,
           'graph':local+.5*assoc}
    results={k:ranks(v,target) for k,v in modes.items()}
    assert [int(r['fields_raw_rank']) for r in prior]==results['local'].tolist()
    with (OUT/'graph_paired.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id',*modes,'bm25_ms','matching_ms','neo4j_ms','rank_ms','total_ms'])
        for i,key in enumerate(data['ids']):
            w.writerow([key,*[r[i] for r in results.values()],*timings[i]])
    report={}
    for cohort,sl in [('first500',slice(500)),('later1500',slice(500,None)),('all',slice(None))]:
        report[cohort]={k:comparison(v[sl],results['local'][sl]) for k,v in results.items()}
    report['timing_p50_p95_ms']=np.percentile(timings,[50,95],axis=0).tolist()
    print('graph',report['all'])
    sup=read('supplementary_runs.csv')
    report['supplementary']={}
    for file in sorted({r['file'] for r in sup}):
        parts=[sorted([r for r in sup if r['file']==file and r['repeat']==str(i)],key=lambda r:int(r['line'])) for i in range(3)]
        keys=['line','bm25','fields','graph']
        values=[[[int(r[k]) for k in keys] for r in part] for part in parts]
        assert values[0]==values[1]==values[2]
        _,raw,fields,aug=np.array(values[0]).T
        report['supplementary'][file]=dict(n=len(raw),bm25=comparison(raw,raw),fields=comparison(fields,raw),graph=comparison(aug,fields))
    report['supplementary_latency_p50_p95_ms']=np.percentile([[float(r[k+'_ms']) for k in ['bm25','fields','graph']] for r in sup],[50,95],axis=0).tolist()
    print(report['supplementary'],report['supplementary_latency_p50_p95_ms'])
    (OUT/'graph_results.json').write_text(json.dumps(report,indent=2),encoding='utf8')


def extraction():
    base=Path('tests/evaluation/results/extractor_compare_20260702_113457')
    raw=json.loads((base/'compare_batch.json').read_text(encoding='utf8'))
    rows=[]
    for model,m in raw['models'].items():
        for item in m['per_paper']:
            matrix=item['confusion_matrix']
            for group in ['overall','all10','without_device']:
                counts=Counter()
                if group=='overall':
                    counts.update({k:matrix['overall'][k] for k in ['tp','fp','fn']})
                else:
                    for k in raw['ontology_categories']:
                        if k=='device' and group=='without_device':
                            continue
                        counts.update({key:matrix['per_category'][k][key] for key in ['tp','fp','fn']})
                rows.append(dict(model=model,paper=item['paper_id'],mode=group,**counts))
    with (OUT/'extraction_recount.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report={}
    for model in raw['models']:
        report[model]={}
        for group in ['overall','all10','without_device']:
            sel=[r for r in rows if r['model']==model and r['mode']==group]
            tp,fp,fn=[sum(r[k] for r in sel) for k in ('tp','fp','fn')]
            report[model][group]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn))
        print(model,report[model])
    (OUT/'extraction_recount.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    graph()
    extraction()
