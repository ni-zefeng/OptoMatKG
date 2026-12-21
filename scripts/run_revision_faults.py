"""Record-integrity controls. The reference is the frozen index, not an expert label."""
import csv
import json
from collections import Counter,defaultdict
from decimal import Decimal
from pathlib import Path
from kg.card_screening import measurements,screen,screen_with_reference,POINT,FIELD
from scripts.run_card_screening import QUERIES

OUT=Path('revision')
RULES={q['property']:q for k,q in QUERIES.items() if k!='current_1V'}
PREFIX={'dark_current':'A','response_time':'s','wavelength':'m'}
POWER={'':0,'m':-3,'u':-6,'µ':-6,'μ':-6,'n':-9,'p':-12}


def cases(row):
    yield 'original',[row]
    base=PREFIX[row['property']]
    old=row['unit'][:-1]
    other='m' if old=='n' else 'n'
    scaled=Decimal(row['value']).scaleb(POWER[old]-POWER[other])
    yield 'equivalent',[dict(row,unit=other+base,value=scaled)]
    yield 'numeric',[dict(row,value=Decimal(row['value'])*10 or Decimal(1))]
    if Decimal(row['value']):
        yield 'unit',[dict(row,unit=other+base)]
    yield 'missing_value',[dict(row,value=None)]
    yield 'wrong_doi',[dict(row,doi='10.invalid/fixture')]
    yield 'wrong_system',[dict(row,system=row['system']+'-other')]
    bias=row['conditions'].get('bias_V',Decimal(0))
    yield 'changed_bias',[dict(row,conditions={'bias_V':bias+1})]
    yield 'missing_record',[]
    yield 'extra_record',[row,dict(row,value=Decimal(row['value'])+1)]


def main():
    summary=defaultdict(Counter)
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f, (OUT/'fault_trials.csv').open('w',newline='',encoding='utf8') as out:
        w=csv.writer(out)
        w.writerow(['index','system','metric','case','original','screen','with_reference'])
        for i,line in enumerate(f):
            card=json.loads(line)
            rows=list(measurements(card))
            for row in rows:
                if row['reason']!='point':
                    continue
                q=RULES[row['property']]
                same=[r for r in rows if r['property']==q['property']]
                if len(same)!=1:
                    continue
                clean=screen(q,same,card['sys_id'])
                trials=[(name,trial,card) for name,trial in cases(row)]
                span=row['source_span']
                raw=span.partition(':')[2].strip()
                match=POINT.fullmatch(raw)
                if match and Decimal(row['value']):
                    alt='m' if row['unit'][:-1]=='n' else 'n'
                    swapped=raw[:match.start('unit')]+alt+PREFIX[q['property']]+raw[match.end('unit'):]
                    head,sep,perf=card['text'].partition('performance:')
                    start=next(m.end() for m in FIELD.finditer(perf.split('|')[0])
                               if perf.startswith(span,m.start(1)))
                    modified=dict(card,text=head+sep+perf[:start]+swapped+perf[start+len(raw):])
                    parsed=[r for r in measurements(modified) if r['property']==q['property']]
                    assert len(parsed)==1 and parsed[0]['unit']!=row['unit']
                    trials.append(('upstream_unit',parsed,modified))
                for name,trial,reference in trials:
                    before=screen(q,trial,card['sys_id'])
                    after=screen_with_reference(q,trial,reference)
                    c=summary[name]
                    c['n']+=1
                    c['baseline_decided']+=before in ('satisfied','violated')
                    c['baseline_accepted']+=before=='satisfied'
                    c['baseline_flips_to_pass']+=before=='satisfied' and clean=='violated'
                    c['guard_decided']+=after in ('satisfied','violated')
                    c['guard_accepted']+=after=='satisfied'
                    c['guard_same']+=after==clean
                    w.writerow([i,card['sys_id'],row['property'],name,clean,before,after])
    for key,s in summary.items():
        print(key,*s.values())
    (OUT/'fault_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
