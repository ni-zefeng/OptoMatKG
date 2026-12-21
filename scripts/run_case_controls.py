"""Audit the five-threshold application and four numerical controls. No cross-system joins."""
import json
import csv
import re
from collections import Counter
from decimal import Decimal
from time import perf_counter
from kg.card_screening import FIELD, NUMBER, measurements, screen_with_reference
from kg.system_ranker import rank_systems
from scripts.live_graph_benchmark import build,retrieve,OUT
from scripts.run_card_screening import QUERIES

RULES=dict(QUERIES)
RULES['time']=dict(QUERIES['time'],value=50,unit='ps')
PROMPTS={'current':'photodetector dark current below 1 nA',
         'current_1V':'photodetector dark current below 1 nA at 1 V',
         'time':'photodetector response time shorter than 50 ps',
         'wavelength':'wavelength 1550 nm',
         'joint':'photodetector at 300 K operating wavelength 1550 nm specific detectivity above 5e11 Jones response time below 50 ps dark current below 1 nA'}
LEVEL={'satisfied':0,'incomparable':1,'missing':1,'conflict':2,'violated':3}
EXTRA={'operating temperature':'temperature','operation temperature':'temperature',
       'operating wavelength':'operating','operation wavelength':'operating',
       'detectivity':'detectivity','specific detectivity':'detectivity'}
TRANS=str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789-')


def point(name,raw):
    if name=='temperature':
        m=re.fullmatch(rf'({NUMBER})\s*K',raw)
        return Decimal(m[1])==300 if m else None
    if name=='operating':
        m=re.fullmatch(rf'({NUMBER})\s*(nm|μm|µm|um)',raw)
        return Decimal(m[1])*(1 if m[2]=='nm' else 1000)==1550 if m else None
    raw=re.sub(r'10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)',lambda m:'10^'+m[1].translate(TRANS),raw)
    raw=re.sub(r'\s*[x×]\s*10\^','e',raw)
    m=re.fullmatch(rf'({NUMBER})\s*Jones',raw)
    return Decimal(m[1])>Decimal('5e11') if m else None


def extra(card):
    text=card['text'].partition('performance:')[2].split('|')[0]
    fields=list(FIELD.finditer(text))
    results={k:[] for k in set(EXTRA.values())}
    for j,f in enumerate(fields):
        k=EXTRA.get(f[1].casefold().strip())
        if k:
            end=fields[j+1].start() if j+1<len(fields) else len(text)
            result=None if len(card['text'])>=2000 and end==len(text) else point(k,text[f.end():end].strip())
            results[k].append(result)
    return {k:('missing' if not v else 'incomparable' if None in v else 'conflict' if len(set(v))>1 else 'satisfied' if v[0] else 'violated') for k,v in results.items()}


def classify(card):
    rows=list(measurements(card))
    result={k:screen_with_reference(q,rows,card) for k,q in RULES.items()}
    result.update(extra(card))
    states=[result[k] for k in ['current','time','temperature','operating','detectivity']]
    result['joint']=max(states,key=LEVEL.get)
    return result,5-states.count('missing')


def main():
    cards,vocab,postings=build()
    totals=Counter()
    names=Counter()
    case=[]
    for c in cards:
        if c['doi'].lower() in ('10.1117/12.382122','10.1117/12.382212','10.1016/j.mejo.2005.04.058'):
            case.append(c)
        if not re.search(r'current|time|wavelength|temperature|detectivity',c['text'].partition('performance:')[2],re.I):
            names[0]+=1
            continue
        result,n=classify(c)
        names[n]+=1
        for k,v in result.items():
            if v!='missing':
                totals[k+'_'+v]+=1
    report={'all_cards':len(cards),'exact_labels_per_card':names,'counts':totals,'probes':{}}
    with (OUT/'case_rankings.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['probe','sys_id','bm25_rank','field_rank','screen_rank','decision','details'])
        for k,text in PROMPTS.items():
            pool=[cards[i] for i in retrieve(text,vocab,postings)]
            order=rank_systems(text,pool,limit=50,cap=None)
            decisions=[classify(c)[0] for c in pool]
            final=sorted(order,key=lambda i:LEVEL[decisions[i][k]])
            report['probes'][k]={mode:Counter(decisions[i][k] for i in ranked[:10]) for mode,ranked in
                [('raw',range(len(pool))),('field',order),('screen',final),('pool',order[:50])]}
            report['probes'][k]['pool']=Counter(d[k] for d in decisions)
            for rank,i in enumerate(final,1):
                w.writerow([k,pool[i]['sys_id'],i+1,order.index(i)+1,rank,decisions[i][k],json.dumps(decisions[i])])
    (OUT/'case_index_records.json').write_text(json.dumps(case,indent=2,ensure_ascii=False),encoding='utf8')
    (OUT/'case_controls.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(names,totals)
    for k,v in report['probes'].items():
        print(k,v['pool'],v['screen'])

if __name__=='__main__':
    main()
