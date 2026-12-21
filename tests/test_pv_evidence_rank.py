from kg.pv_evidence_rank import Record, rerank
import unittest
class EvidenceTest(unittest.TestCase):
 def setUp(self):
  base=dict(voc='0.8',jsc='20',ff=75,pce=13,voc_anchor=2,jsc_anchor=2)
  self.r={i:Record.from_row(dict(base,**kw)) for i,kw in enumerate([{},dict(pce='13.01'),dict(ff=''),dict(jsc='19.99'),dict(jsc_anchor=0),dict(voc='NaN')])}
 def test_priority(self):
  c=[9,3,4,1,2,0]
  for k,expected in [('base',c),('numeric',[4,1,2,0,9,3]),('text',[1,2,0,4,9,3]),('physical',[0,2,1,4,9,3])]:
   self.assertEqual(rerank(c,self.r,.8,20,k),expected)
 def test_missing(self):
  self.assertEqual(self.r[5].status(.8,20),'unknown')
  self.assertEqual(self.r[2].physical,'unknown')
  self.assertEqual(self.r[0].physical,'consistent')
  self.assertEqual(self.r[1].physical,'review')
  self.assertRaises(ValueError,rerank,[],self.r,None,20)
 def test_no_filter(self):
  self.assertEqual(rerank([3,5,9],self.r,2,40),[3,5,9])
if __name__=='__main__':unittest.main()
