"""Metamorphic checks using parsed magnitudes. No source-level labels are inferred."""
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from kg.card_screening import measurements,screen

# Independent reference factors expressed in nano-units.
FACTORS={'A':10**9,'mA':10**6,'uA':1000,'nA':1,'pA':.001,
         's':10**9,'ms':10**6,'us':1000,'ns':1,'ps':.001,
         'm':10**9,'mm':10**6,'um':1000,'nm':1}
NANO={'dark_current':'nA','response_time':'ns','wavelength':'nm'}


def main():
    counts=Counter()
    errors=[]
    def check(name,expected,q,records):
        counts[name]+=1
        actual=screen(q,records,records[0]['system'])
        if actual!=expected:
            errors.append([name,records[0]['system'],expected,actual])
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        for line in f:
            for r in measurements(json.loads(line)):
                if r['reason']!='point':
                    continue
                unit=r['unit'].replace('µ','u').replace('μ','u')
                x=Decimal(r['value'])*Decimal(str(FACTORS[unit]))
                q=dict(property=r['property'],unit=NANO[r['property']],value=x,operator='=')
                check('unit_equivalence','satisfied',q,[r])
                check('strict_boundary','violated',dict(q,operator='<'),[r])
                check('inclusive_boundary','satisfied',dict(q,operator='<='),[r])
                check('missing_doi','incomparable',q,[dict(r,doi='')])
                check('wrong_condition','incomparable',dict(q,conditions={'bias_V':2}),[dict(r,conditions={'bias_V':1})])
                check('conflicting_values','conflict',q,[r,dict(r,value=Decimal(r['value'])+1)])
                check('other_system_ignored','satisfied',q,[r,dict(r,system='other',value=Decimal(r['value'])+1)])
    result=dict(counts=counts,total=sum(counts.values()),errors=errors)
    Path('revision/measurement_checks.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(counts,len(errors),errors[:2])
    assert not errors and counts


if __name__=='__main__':
    main()
