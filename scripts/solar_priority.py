from scripts.raw_scan import *
import unicodedata
from decimal import Decimal
def read(n):
    with (out/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
files={r['doi']:r['file'] for r in read('files.csv')}
a=[]
for r in read('solar.csv'):
    if not r['four_pass']:continue
    delta=abs(Decimal(r['pce_at_100mW'])-Decimal(r['pce']))
    flag=r['four_pass']=='1'
    if not flag and delta<=1:continue
    doi,idx=r['system'].split('#sys')
    obj=json.loads((src/files[doi]).read_bytes())
    txt=' '.join(unicodedata.normalize('NFKC',obj['query']).replace('−','-').split())
    terms=list(re.finditer(r'(?i)(?<![\d.])(?:100\s*mW\s*(?:/\s*cm\^?2|[·⋅]?\s*cm\^?-2)|1000\s*W\s*(?:/\s*m\^?2|m\^?-2)|(?:one|1)[ -]sun\b)',txt))
    metrics=obj['content']['structured_output']['investigated_systems'][int(idx)]['performance_metrics']
    methods=sorted({str(m.get('measurement_method') or '') for m in metrics if str(m.get('name')).lower() in ['open circuit voltage','short circuit current density','power conversion efficiency','fill factor']})
    a.append(dict(priority=1 if flag and delta>1 else 2 if flag else 3,doi=doi,**r,diff_pp=delta,methods=' | '.join(methods),light_mentions=len(terms),excerpt=' ... '.join(txt[max(0,m.start()-100):m.end()+100] for m in terms[:3]),same_device='',same_conditions='',measured_or_simulated='',verdict=''))
a.sort(key=lambda r:(r['priority'],r['doi']))
with (out/'priority_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
print(len(a),len({r['doi'] for r in a}),collections.Counter((r['priority'],bool(r['light_mentions'])) for r in a),len({r['doi'] for r in a if r['light_mentions']}))
print([(r['system'],r['light_mentions']) for r in a if r['priority']==1])
