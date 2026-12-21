import unittest
from kg.system_ranker import expand_query, matched_fields, rank_systems


class TestSystemRanking(unittest.TestCase):
    def test_alias_boundary(self):
        self.assertEqual(expand_query('PL emission in PLED'),'photoluminescence emission in PLED')

    def test_phrases(self):
        card='performance: PL: 5, PL: 6, Dark Current: 2 nA | processes: annealing'
        self.assertEqual(matched_fields('PL and annealing',card),(1,1))
        self.assertEqual(matched_fields('dark-current, annealing',card),(1,1))

    def test_cap_and_stability(self):
        cards=[dict(doi=d,sys_id=str(i),text='') for i,d in enumerate('aaab')]
        self.assertEqual(rank_systems('',cards),[0,1,3])
        self.assertEqual(rank_systems('',cards+[cards[1]],cap=None),[0,1,2,3])
        cards[2]['text']='performance: dark current: 1 | processes: annealing'
        self.assertEqual(rank_systems('dark current annealing',cards,limit=1),[2])
