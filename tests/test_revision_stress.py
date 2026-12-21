import unittest
import numpy as np
from scripts.run_article_edges import propagate
from scripts.run_revision_noise import ranks
from kg.card_screening import measurements,screen_with_reference


class StressControls(unittest.TestCase):
    def test_group_boundaries(self):
        a=np.array([[0,0,1],[3,4,4]])
        b=np.array([[2,3,1],[7,0,1]])
        np.testing.assert_array_equal(propagate(a,b),[[3,3,1],[7,1,1]])

    def test_zero_bonus(self):
        target=np.eye(12,dtype=bool)
        np.testing.assert_array_equal(ranks(np.zeros_like(target,dtype=float),target),[*range(1,11),0,0])

    def test_frozen_source(self):
        card=dict(text='performance: Dark Current: 2 nA',doi='10.test/a',sys_id='10.test/a#sys0')
        r=list(measurements(card))[0]
        q=dict(property='dark_current',operator='<',value=1,unit='nA')
        self.assertEqual(screen_with_reference(q,[r],card),'violated')
        self.assertEqual(screen_with_reference(q,[dict(r,value=2000,unit='pA')],card),'violated')
        self.assertEqual(screen_with_reference(q,[dict(r,unit='pA')],card),'incomparable')
        self.assertEqual(screen_with_reference(q,[],card),'incomparable')
        upstream=dict(card,text='performance: Dark Current: 2 pA')
        self.assertEqual(screen_with_reference(q,list(measurements(upstream)),upstream),'satisfied')
