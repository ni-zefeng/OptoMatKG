import unittest
from kg.card_screening import measurements,screen
from scripts.score_card_review import agreement


class Screening(unittest.TestCase):
    def check(self,text,expected,bias=False,doi='10.a/b'):
        target='10.a/b#sys1'
        raw=dict(text='performance: '+text,sys_id=target,doi=doi)
        q=dict(property='dark_current',operator='<',value=1,unit='nA')
        if bias:
            q['conditions']={'bias_V':1}
        self.assertEqual(screen(q,list(measurements(raw)),target),expected)

    def test_conditions(self):
        self.check('Dark Current: 30 pA at 1 V bias','satisfied',True)
        self.check('Dark Current: 30 pA at -1 V bias','incomparable',True)
        self.check('Dark Current: 30 pA','incomparable',True)
        self.check('Dark Current: 1e-12 A (at 1 V), I–V: baseline','satisfied',True)

    def test_ambiguity(self):
        self.check('Dark Current: 1 nA','violated')
        self.check('Dark Current: 1 nA, Dark Current: 30 pA','conflict')
        for s in ['<1 nA','~1 nA','1-2 nA','30 pA/cm2','30','-2 nA','30 pA, uncertain']:
            self.check('Dark Current: '+s,'incomparable')
        self.check('Dark Current Density: 30 pA','missing')
        self.check('Dark Current: 30 pA','incomparable',doi='other')

    def test_kappa(self):
        self.assertEqual(agreement(['a','b'],['a','b']),(1,1))
        self.assertEqual(agreement(['a','a'],['a','a']),(1,None))
        self.assertEqual(agreement(['a','b'],['b','a']),(0,-1))
