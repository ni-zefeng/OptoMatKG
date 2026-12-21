"""Corpus census and blinded sampling. Counts are automatic decisions only."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from kg.card_screening import measurements,screen

OUT=Path('revision')
QUERIES={
    'current':dict(property='dark_current',operator='<',value=1,unit='nA'),
    'current_1V':dict(property='dark_current',operator='<',value=1,unit='nA',conditions={'bias_V':1}),
    'time':dict(property='response_time',operator='<',value=10,unit='ns'),
    'wavelength':dict(property='wavelength',operator='=',value=1550,unit='nm')
}


def main():
    reasons=defaultdict(Counter)
    states=defaultdict(Counter)
    review=defaultdict(list)
    total=0
    capped=0
    no_section=0
    multi=Counter()
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as src, (OUT/'numeric_cards.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','doi','system',*QUERIES,'spans'])
        for i,line in enumerate(src):
            card=json.loads(line)
            total+=1
            capped+=len(card['text'])>=2000
            no_section+='performance:' not in card['text']
            rows=list(measurements(card))
            if not rows:
                continue
            for r in rows:
                reasons[r['property']][r['reason']]+=1
                review[r['property']].append([card['doi'],card['sys_id'],r['source_span']])
            flags={k:screen(q,rows,card['sys_id']) for k,q in QUERIES.items()}
            for k,state in flags.items():
                if state!='missing':
                    states[k][state]+=1
            wanted=[flags[k] for k in ('current','time','wavelength')]
            multi['at_least_two_named']+=wanted.count('missing')<=1
            multi['all_three_named']+='missing' not in wanted
            multi['all_three_pass']=multi['all_three_pass']+int(all(v=='satisfied' for v in wanted))
            w.writerow([i,card['doi'],card['sys_id'],*flags.values(),json.dumps([r['source_span'] for r in rows],ensure_ascii=False)])
    rng=random.Random(42)
    selected=[]
    seen=set()
    for group in sorted(review):
        values=review[group]
        rng.shuffle(values)
        count=0
        for rec in values:
            if rec[0].casefold() in seen:
                continue
            seen.add(rec[0].casefold())
            selected.append(rec)
            count+=1
            if count==30:
                break
    rng.shuffle(selected)
    for name in ['A','B']:
        path=OUT/f'card_review_{name}.csv'
        if path.exists():
            continue
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['item','doi','system','card_field','support','source_location','source_value','conditions','notes'])
            for i,row in enumerate(selected):
                w.writerow([f'R{i+1:03}',*row,'','','','',''])
    result=dict(cards=total,at_length_cap=capped,no_performance_section=no_section,fields=reasons,decisions=states,joint=multi,sampled=len(selected),queries=QUERIES)
    (OUT/'numeric_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(total,dict(reasons),dict(states),multi,len(selected))


if __name__=='__main__':
    main()
