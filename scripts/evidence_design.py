from pair_design import *
import pair_design as base
out=Path('revision/evidence_rank');out.mkdir(exist_ok=True)
base.out=out
orig=load('revision/paired_fields/cases.csv')
seen={(D(r['vmin']),int(r['jmin'])) for r in orig if r['vmin']}
blocked={doi(r['system']) for r in orig}|{doi(r['gold']) for r in load('revision/dense_v3/queries.csv')}|{doi(r[3]) for r in json.loads(Path('revision/query_manifest.json').read_text(encoding='utf8'))}
ids={json.loads(t)['sys_id']:i for i,t in enumerate(meta.open(encoding='utf8'))}
rows=load('revision/raw_audit/solar.csv');rng=random.Random(20261218);rng.shuffle(rows);cases=[]
for r in rows:
 sid=r['system'];v=D(r['voc']);a=D(r['jsc'])
 if doi(sid) in blocked or not (D('.05')<=v<=4 and 1<=a<=100):continue
 vl=(v//D('.05'))*D('.05');jl=int(a)
 if (vl,jl) in seen:continue
 seen.add((vl,jl));blocked.add(doi(sid))
 q=f'Retrieve photovoltaic devices with an open-circuit voltage of at least {vl:.2f} V and a short-circuit current density of at least {jl} mA/cm2.'
 cases.append(dict(qid=len(cases),card=ids[sid],system=sid,vmin=vl,jmin=jl,query=q))
 if len(cases)==100:break
assert sha(meta)==json.loads(Path('revision/dense_v3/qwen.json').read_text())['meta']
save('cases.csv',cases)
cfg=dict(n=len(cases),sha=sha(out/'cases.csv'),meta=sha(meta),seed=20261218,scope='Only numeric photovoltaic queries. Keep original 500 candidates and frozen models. No tuned weights.',order='Stable thresholds, then both Voc/Jsc text anchors, then PCE residual <=1 pp at assumed 100 mW/cm2. Flag conflicts. Unknown separate. Same rules for Qwen3 + GTE.',checks='Exact source, additional FF and PCE joint text localization not used by ranking, ten-slot yield and any-hit rates. Compare fixed methods with paired tests. Automatic proxies only.')
(out/'lock.json').write_text(json.dumps(cfg,indent=2));print(len(cases))
