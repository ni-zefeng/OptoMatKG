"""Screen explicit point measurements in indexed cards, without inferring source support."""
import re
from decimal import Decimal
from kg.constraint_audit import judge, quantity

FIELDS = {'dark current':'dark_current', 'response time':'response_time',
          'wavelength':'wavelength'}
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
POINT = re.compile(rf'(?P<num>{NUMBER})\s*(?P<unit>[a-zA-Zµμ]+)'
                   rf'(?:\s*(?:at\s+|@\s*|\(\s*(?:at\s+)?)(?P<bias>{NUMBER})\s*V(?:\s+bias)?\s*\)?)?')
FIELD = re.compile(r'(?:^|[,;])\s*([^\W\d_][^,:;|]{0,119}?)\s*:\s*')


def measurements(card):
    """Retain the original field span, including uninterpretable values."""
    _, sep, text = card['text'].partition('performance:')
    if not sep:
        return
    text=text.split('|')[0]
    parts=list(FIELD.finditer(text))
    for i,field in enumerate(parts):
        metric=FIELDS.get(field[1].strip().casefold())
        if not metric:
            continue
        end=parts[i+1].start() if i+1<len(parts) else len(text)
        raw=text[field.end():end].strip()
        row=dict(property=metric,system=card['sys_id'],doi=card['doi'],
                 source_span=text[field.start(1):end].strip(),conditions={},reason='unsupported')
        match=POINT.fullmatch(raw)
        if not raw:
            row['reason']='empty'
        elif match and raw.count('(')==raw.count(')'):
            unit=match['unit']
            if metric=='response_time' and unit=='sec':
                unit='s'
            try:
                number=quantity(metric,match['num'],unit)
            except KeyError:
                row['reason']='unit'
            else:
                if number<0 or (metric!='dark_current' and number==0):
                    row['reason']='nonphysical_or_signed'
                else:
                    row.update(value=match['num'],unit=unit,reason='point')
                    if match['bias'] is not None:
                        row['conditions']['bias_V']=Decimal(match['bias'])
        if len(card['text']) >= 2000 and end==len(text):
            row['reason']='possibly_truncated'
        yield row


def screen(query, rows, system):
    """Reject inconsistent provenance and abstain for unresolved duplicate records."""
    matching=[r for r in rows if r['property']==query['property'] and r['system']==system]
    if not matching:
        return 'missing'
    if any(not r['doi'] or r['doi'].casefold()!=system.split('#')[0].casefold()
           or r['reason']!='point' for r in matching):
        return 'incomparable'
    return judge(query,matching,system)


def agrees_with_card(row, card):
    """Check one parsed point against a separately retained card, not the source paper."""
    if not card.get('doi') or not row.get('source_span') or row.get('reason')!='point':
        return False
    if row.get('system')!=card.get('sys_id') or row.get('doi')!=card['doi']:
        return False
    if card['doi'].casefold()!=card['sys_id'].split('#')[0].casefold():
        return False
    for original in measurements(card):
        if original['reason']!='point':
            continue
        if any(row.get(k)!=original[k] for k in ('source_span','conditions','property')):
            continue
        try:
            return quantity(row['property'],row['value'],row['unit'])==quantity(
                original['property'],original['value'],original['unit'])
        except (ValueError,KeyError,AttributeError,ArithmeticError):
            return False
    return False


def screen_with_reference(query, rows, card):
    """Abstain if the supplied measurements differ from the retained card."""
    from collections import Counter
    metric=query['property']
    observed=[r for r in rows if r.get('property')==metric]
    expected=[r for r in measurements(card) if r['property']==metric]
    if Counter(r.get('source_span') for r in observed)!=Counter(r['source_span'] for r in expected):
        return 'incomparable'
    if not all(agrees_with_card(r,card) for r in observed):
        return 'incomparable'
    return screen(query,observed,card['sys_id'])
