import unittest
from tests.evaluation.metrics import ndcg_at_k

class TestDoiRanking(unittest.TestCase):
    def test_duplicate_card(self):
        a,b = ('10.1/abc','0'),('10.1abc','1')
        self.assertEqual(ndcg_at_k([a,b],[a]),1)
        self.assertEqual(ndcg_at_k([a,b],[a,b]),1)

    def test_duplicate_consumes_rank(self):
        a,b = ('10.1/abc','0'),('10.1/xyz','1')
        self.assertAlmostEqual(ndcg_at_k([a,a,b],[a,b]),1.5/(1+1/1.584962500721156))
        self.assertEqual(ndcg_at_k([a,b],[b],1),0)
        self.assertIsNone(ndcg_at_k([a],[]))
