"""Rank retrieved systems by query phrase matches and preserve article diversity."""
import math
import re
from collections import Counter


ALIASES = {
    'photoluminescence':'PL', 'open circuit voltage':'Voc',
    'short circuit current density':'Jsc', 'power conversion efficiency':'PCE',
    'external quantum efficiency':'EQE', 'internal quantum efficiency':'IQE',
    'fill factor':'FF', 'electroluminescence':'EL',
    'atomic layer deposition':'ALD', 'chemical vapor deposition':'CVD',
    'molecular beam epitaxy':'MBE', 'physical vapor deposition':'PVD',
    'full width at half maximum':'FWHM', 'light emitting diode':'LED',
    'x ray diffraction':'XRD', 'scanning electron microscopy':'SEM',
    'transmission electron microscopy':'TEM'
}

SHORT_TERMS = {abbr.casefold() for abbr in ALIASES.values() if len(abbr)==2}


def expand_query(text):
    """Expand case-sensitive standalone abbreviations in their phrase context."""
    for label, abbr in ALIASES.items():
        text = re.sub(r'\b'+re.escape(abbr)+r'\b', label, text)
    return text


def canonical(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def matched_fields(query, card):
    """Count distinct performance and process names explicitly present in the query."""
    text = ' ' + canonical(query) + ' '
    matches = {'performance': set(), 'processes': set()}
    for part in card.split('|'):
        field, _, values = part.strip().partition(':')
        field = field.casefold()
        if field not in matches:
            continue
        for item in re.split('[,;]', values):
            label = canonical(item.partition(':')[0])
            if (len(label) >= 3 or label in SHORT_TERMS) and ' '+label+' ' in text:
                matches[field].add(label)
    return tuple(len(matches[f]) for f in ('performance','processes'))


def rank_systems(query, cards, limit=10, cap=2, fields=('performance','processes')):
    """Return positions in the BM25 list. The per-DOI cap is strict."""
    if limit < 1 or (cap is not None and cap < 1):
        raise ValueError('limit and cap must be positive')
    def score(i):
        p, f = matched_fields(query,cards[i]['text']) if fields else (0,0)
        bonus = (p if 'performance' in fields else 0)+(f if 'processes' in fields else 0)
        return math.log2(i+1)-bonus
    seen=set()
    counts=Counter()
    result=[]
    for i in sorted(range(len(cards)),key=score):
        card=cards[i]
        doi=card['doi'].casefold()
        key=(doi,card['sys_id'].casefold())
        if key in seen or (cap is not None and counts[doi]>=cap):
            continue
        seen.add(key)
        counts[doi]+=1
        result.append(i)
        if len(result)==limit:
            break
    return result
