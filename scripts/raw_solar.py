from scripts.raw_compare import *
from decimal import Decimal
import unicodedata
def read(file):
    with (out/file).open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
def write(file,data):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader();w.writerows(data)
errors=[]
actual=0
for r in read('files.csv'):
    if r['status']!='ok':
        obj=json.loads((src/r['file']).read_bytes())
        val=obj.get('query','')
        actual+=bool(isinstance(val,str) and val.strip())
        errors.append(dict(file=r['file'],query_chars=len(val or ''),keys=str(list(obj.get('content',{}).get('structured_output',{})))[:300]))
write('exceptions.csv',errors)
print('extra text',actual)
names={'open circuit voltage':'voc','short circuit current density':'jsc','fill factor':'ff','power conversion efficiency':'pce'}
counts=defaultdict(Counter)
evidence={}
for r in read('anchors.csv'):
    counts[r['name']][int(r['level'])]+=1
    if r['name'] in names:evidence[r['system'],int(r['ordinal'])]=int(r['level'])
write('evidence_rates.csv',[dict(metric=k,n=sum(c.values()),absent=c[0],number_unit=c[1]+c[2],near_name=c[2]) for k,c in sorted(counts.items(),key=lambda v:-sum(v[1].values()))])
print(sum(counts.values(),Counter()))
solar=defaultdict(lambda:defaultdict(list))
invalid=[]
for file,systems,facts in chunks():
    for sid,_,_,n in systems:
        if n==-1:invalid.append(dict(file=file[0],system=sid))
    for sid,i,name,v,u,desc,remark,source in facts:
        k=names.get(norm(name))
        if not k:continue
        unit=unicodedata.normalize('NFKC',u).replace('−','-').replace(' ','').replace('·','').replace('^','')
        mult={'voc':{'V':1,'mV':.001},'jsc':{'mA/cm2':1,'mAcm-2':1,'A/m2':.1,'A/cm2':1000},'ff':{'%':1},'pce':{'%':1}}[k].get(unit)
        value=None
        if mult and (sid,i) in evidence and not desc:
            value=Decimal(v)*Decimal(str(mult))
            if value<=0 or (k in ('pce','ff') and value>100):value=None
        solar[sid][k].append((value,evidence.get((sid,i),0),remark))
write('invalid_metrics.csv',invalid)
output=[]
for sid,fields in solar.items():
    valid={k:a[0] for k,a in fields.items() if len(a)==1 and a[0][0] is not None}
    if not {'voc','jsc'}<=valid.keys():continue
    pair=valid['voc'][0]>=Decimal('0.8') and valid['jsc'][0]>=20
    rec=dict(system=sid,pair_pass=int(pair),min_anchor=min(valid[k][1] for k in ('voc','jsc')))
    for k in names.values():
        val,level,remark=valid.get(k,('',0,''))
        rec.update({k:val,k+'_anchor':level,k+'_remark':remark})
    rec['four_pass']=int(pair and rec['ff']>=70 and rec['pce']>=12) if len(valid)==4 else ''
    rec['pce_at_100mW']=rec['voc']*rec['jsc']*rec['ff']/100 if len(valid)==4 else ''
    output.append(rec)
write('solar.csv',output)
for key in ['pair_pass','four_pass']:
    a=[r for r in output if r[key]!='']
    print(key,len(a),sum(r[key] for r in a),len({r['system'].split('#')[0] for r in a if r[key]}),Counter(min(r[k+'_anchor'] for k in (['voc','jsc'] if key=='pair_pass' else list(names.values()))) for r in a if r[key]))
print('conditional',sum(abs(r['pce_at_100mW']-r['pce'])<=1 for r in a))
