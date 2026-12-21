import unittest
from kg.constraint_audit import judge


class PointEvidence(unittest.TestCase):
    def test_current(self):
        q = dict(property='dark_current', operator='<', value=1, unit='nA',
                 conditions={'bias_V': -1})
        a = dict(q, system='S', doi='fixture', source_span='fixture', value=800, unit='pA')
        b = dict(a, value=1000)
        self.assertEqual(judge(q,[a],'S'),'satisfied')
        self.assertEqual(judge(q,[b],'S'),'violated')
        self.assertEqual(judge(q,[a,b],'S'),'conflict')
        self.assertEqual(judge(q,[a],'T'),'missing')
        for row in [dict(a, unit='A/cm2'),dict(a, conditions={}),dict(a, doi=''),
                    dict(a, value='0-800'),dict(a, value='NaN')]:
            self.assertEqual(judge(q,[row],'S'),'incomparable')

    def test_wavelength(self):
        q = dict(property='wavelength',operator='=',value=1550,unit='nm')
        for unit in ['um','μm','µm']:
            a = dict(q,system='S',doi='fixture',source_span='fixture',value=1.55,unit=unit)
            self.assertEqual(judge(q,[a],'S'),'satisfied')
