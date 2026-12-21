"""Stable, offline screening for normalized photovoltaic Voc/Jsc lower bounds."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional

def positive(value):
    try:
        x = Decimal(str(value))
        return x if x.is_finite() and x > 0 else None
    except InvalidOperation:
        return None

@dataclass(frozen=True)
class Record:
    voc: Optional[Decimal]
    jsc: Optional[Decimal]
    located: bool
    residual: Optional[Decimal]

    @classmethod
    def from_row(cls, row):
        """Inputs in V, mA/cm², % and %. No unit guessing or imputation."""
        v, j, ff, pce = [positive(row.get(k)) for k in ('voc','jsc','ff','pce')]
        residual = None
        if v and j and ff and pce and ff <= 100 and pce <= 100:
            residual = abs(pce - v*j*ff/100)
        located = bool(v and j and all(str(row.get(k)) == '2' for k in ('voc_anchor','jsc_anchor')))
        return cls(v, j, located, residual)

    @property
    def physical(self):
        if self.residual is None:
            return 'unknown'
        return 'consistent' if self.residual <= 1 else 'review'

    def status(self, voltage, current):
        if self.voc is None or self.jsc is None:
            return 'unknown'
        return 'pass' if self.voc >= voltage and self.jsc >= current else 'fail'

MISSING = Record(None, None, False, None)

def rerank(candidates, records, vmin, jmin, stage='physical'):
    """Return all candidate IDs. Only pass labels meet bounds. Caller must filter
    unknowns/failures before presenting eligible systems. Apply only to the
    performance-only route. Residual assumes 100 mW/cm², never a hard gate.
    """
    if stage not in ('base','numeric','text','physical'):
        raise ValueError(stage)
    v, j = positive(vmin), positive(jmin)
    if v is None or j is None:
        raise ValueError('Two positive lower bounds required')
    def priority(cid):
        r = records.get(cid, MISSING)
        if r.status(v,j) != 'pass':
            return (0,0,0)
        return (1,int(stage != 'numeric' and r.located),
                {'consistent':1,'unknown':0,'review':-1}[r.physical] if stage=='physical' else 0)
    return list(candidates) if stage=='base' else sorted(candidates,key=priority,reverse=True)
