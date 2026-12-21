from scripts.raw_scan import *
from scripts.replay_bm25_revision import tokens
from decimal import Decimal
import numpy as np,unicodedata,math
p=Path('revision/paper')
def read(n):
    with (out/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(n,rs):
    with (p/n).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
files={r['doi']:r['file'] for r in read('files.csv')}
rows=[r for r in read('solar.csv') if r['four_pass']]
fields=['voc','jsc','ff','pce']
power=re.compile(r'(?i)(?<![\d.])(?:100\s*mW\s*(?:/\s*cm\^?2|[·⋅]?\s*cm\^?-2)|1000\s*W\s*(?:/\s*m\^?2|m\^?-2)|(?:one|1)[ -]sun\b)')
audit=[]
for r in rows:
    doi,i=r['system'].split('#sys')
    v=json.loads((src/files[doi]).read_bytes())
    text=' '.join(unicodedata.normalize('NFKC',v['query']).replace('−','-').split())
    ms=[m for m in v['content']['structured_output']['investigated_systems'][int(i)]['performance_metrics'] if str(m.get('name')).lower().strip() in ['open circuit voltage','short circuit current density','fill factor','power conversion efficiency']]
    remarks=' '.join(str(m.get(k) or '') for m in ms for k in ['remark','measurement_method'])
    sim=bool(re.search(r'simulat(?:ed|ion|ing)|theoretic|scaps|apsys|numerical model',remarks,re.I))
    methods=bool(re.search(r'experiment|measur|solar simulator|source.?meter',remarks,re.I))
    err=float(Decimal(r['pce_at_100mW'])-Decimal(r['pce']))
    hits=list(power.finditer(text))
    audit.append(dict(**r,doi=doi,error_pp=err,flag=int(abs(err)>1),light_doc=int(bool(hits)),light_record=int(bool(power.search(unicodedata.normalize('NFKC',remarks).replace('−','-')))),light_all=int(len(ms)==4 and all(power.search(unicodedata.normalize('NFKC',str(m.get('remark'))+' '+str(m.get('measurement_method'))).replace('−','-')) for m in ms)),simulation_hint=int(sim),measurement_hint=int(methods),anchors=sum(r[k+'_anchor']=='2' for k in fields),method_text=remarks,light_excerpt=text[max(0,hits[0].start()-110):hits[0].end()+110] if hits else ''))
write('physics.csv',audit)
stats=[]
for label,part in [('all',audit),('document',[r for r in audit if r['light_doc']]),('record',[r for r in audit if r['light_record']]),('all_fields',[r for r in audit if r['light_all']]),('screened',[r for r in audit if r['four_pass']=='1']),('flagged',[r for r in audit if r['flag']])]:
    if not part:continue
    a=np.array([r['error_pp'] for r in part])
    stats.append(dict(group=label,n=len(a),dois=len(set(r['doi'] for r in part)),mae=np.abs(a).mean(),rmse=np.sqrt((a*a).mean()),median_abs=np.median(abs(a)),within1=sum(abs(a)<=1),allanchors=sum(r['anchors']==4 for r in part),sim=sum(r['simulation_hint'] for r in part),measurement=sum(r['measurement_hint'] for r in part)))
write('physics_stats.csv',stats)
write('priority.csv',[r for r in audit if r['flag'] or r['four_pass']=='1'])
print((p/'physics_stats.csv').read_text(encoding='utf-8-sig'))
tasks=json.loads((p/'tasks.json').read_text())
pred=dict(np.load(p/'pv_scores.npz'))
ids=pred.pop('ix')
c=[json.loads(l) for l in Path('kg/embeddings/e5_index/meta.jsonl').open(encoding='utf8')]
assert all(c[j]['sys_id'].lower()==r['system'].lower() for j,r in zip(ids,rows))
docs=[collections.Counter(tokens(c[i]['text'])) for i in ids]
df=collections.Counter(w for d in docs for w in d)
avg=np.mean([sum(d.values()) for d in docs])
def bm(t,d):
    return sum(math.log1p((555-df[w]+.5)/(df[w]+.5))*d[w]*2.2/(d[w]+1.2*(.25+.75*sum(d.values())/avg)) for w in sorted(set(tokens(t))) if w in d)
pred['bm25']=np.array([[bm(t['query'],d) for d in docs] for t in tasks])
assert len(pred)==4 and all(x.shape==(24,555) and np.isfinite(x).all() for x in pred.values())
report=[]
for i,t in enumerate(tasks):
    valid=np.array([all(Decimal(r[k])>=Decimal(str(z)) for k,z in zip(fields,t['thresholds'])) for r in rows])
    if t['thresholds']==[.8,20,70,12]:assert sum(valid)==16
    for k in list(pred)+['gte_filter']:
        order=np.argsort(-pred[k.split('_')[0]][i],kind='stable')
        if k=='gte_filter':order=order[valid[order]]
        top=order[:10]
        report.append(dict(task=i+1,d=t['d'],query=t['query'],model=k,eligible=sum(valid),returned=len(top),hits=sum(valid[top]),success=int(valid[top].any()),top=json.dumps([rows[j]['system'] for j in top])))
write('screening.csv',report)
summary=[]
for k in list(pred)+['gte_filter']:
    for d in [0,1,2,3,4]:
        sub=[r for r in report if r['model']==k and (not d or r['d']==d)]
        pos=[r for r in sub if r['eligible']]
        summary.append(dict(model=k,d=d,answerable=len(pos),hits=sum(r['hits'] for r in pos),precision10=sum(r['hits'] for r in pos)/(10*len(pos)),success=sum(r['success'] for r in pos),empty=len(sub)-len(pos),empty_abstained=sum(not r['returned'] and not r['eligible'] for r in sub)))
write('screen_stats.csv',summary)
print([r for r in summary if not r['d']])
print([r['eligible'] for r in report if r['model']=='gte'])

