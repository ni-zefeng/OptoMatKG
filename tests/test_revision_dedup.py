"""Synthetic tests of the reranking evaluation protocol."""
import unittest
from scripts.score_dedup_revision import article_representatives, evaluate


class DedupProtocol(unittest.TestCase):
    def test_late_can_recover_second_system(self):
        docs={1:'a',2:'b',3:'a'}
        scores={1:0,2:1,3:2}
        base=article_representatives([1,2,3],docs)
        early=sorted(base,key=scores.get,reverse=True)
        late=article_representatives(sorted(docs,key=scores.get,reverse=True),docs)
        self.assertEqual(evaluate(early,docs,'a',{3}),[2,0])
        self.assertEqual(evaluate(late,docs,'a',{3}),[1,1])

    def test_missing_target(self):
        self.assertEqual(evaluate([],{},'a',set()),[0,0])

    def test_first_card_per_article(self):
        self.assertEqual(article_representatives([3,2,1],{1:'a',2:'b',3:'a'}),[3,2])
