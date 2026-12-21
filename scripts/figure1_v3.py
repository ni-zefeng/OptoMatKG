from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon
mpl.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none','pdf.fonttype':42})
p=Path('revision/paper')
fig=plt.figure(figsize=(16,7.4))
a=fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(740,0))
a.axis('off')
blue='#315886'; gray='#626F7B'; sky='#D9EAF9'; mint='#DDEEDA'; pink='#F5DFE5'; yellow='#FFF6CC'; lilac='#EADDF1'; peach='#FFE6C6'
def txt(x,y,s,z=17,b=False,c='#131C26',left=False):
 a.text(x,y,s,fontsize=z,weight='bold' if b else 'normal',color=c,ha='left' if left else 'center',va='center')
def node(x,y,w,s,col='white',sub='',h=64):
 a.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=11',fc=col,ec='#8797A4',lw=.95))
 txt(x,y-14 if sub else y,s,17)
 if sub:txt(x,y+16,sub,14,False,'#35485B')
def edge(*pts):
 a.plot(*zip(*pts),lw=1.45,color=blue)
 x,y=pts[-1];u,v=pts[-2];i=(x>u)-(x<u);j=(y>v)-(y<v)
 a.add_patch(Polygon([(x,y),(x-12*i+5*j,y-12*j-5*i),(x-12*i-5*j,y-12*j+5*i)],fc=blue,zorder=4))
# System construction
node(157,81,274,'Scientific literature',sky,'Optoelectronic materials',100)
node(486,81,280,'LLM extraction',sky,'Domain ontology',100)
node(854,81,348,'Knowledge graph',mint,'DOI and system identifier',100)
node(1320,81,410,'Linked source records',sky,'Metric values and source text',100)
for x,u in [(294,346),(626,680),(1028,1115)]:edge((x,81),(u,81))
# Two inputs to search
edge((854,131),(854,185),(345,185),(345,344))
txt(600,164,'System profiles and typed labels',15,c=gray)
node(150,353,254,'User query',yellow,'Material requirements',98)
edge((277,353),(336,353))
from matplotlib.patches import Circle
a.add_patch(Circle((345,353),9,color=blue))
for y,t,u,col in [(278,'Dense retrieval','Qwen3-Embedding-0.6B',sky),(428,'Graph retrieval','Typed label matching',mint)]:
 node(554,y,308,t,col,u,98)
 edge((345,353),(370,353),(370,y),(400,y))
 a.plot([708,748,748],[y,y,353],color=blue,lw=1.45)
edge((748,353),(784,353))
node(884,353,200,'Weighted RRF',yellow,'Candidate pool',98)
for y,t,u in [(278,'LambdaMART','Domain ranking'),(428,'GTE reranker','Cross-encoder')]:
 node(1156,y,226,t,lilac,u,98)
 edge((984,353),(1013,353),(1013,y),(1043,y))
 a.plot([1269,1298,1298],[y,y,353],color=blue,lw=1.45)
edge((1298,353),(1328,353))
node(1432,353,208,'Rank fusion',peach,'Ranked systems',98)
# Records and ranked candidates meet at screening
edge((1525,81),(1570,81),(1570,521),(1132,521),(1132,546))
edge((1432,402),(1432,495),(884,495),(884,546))
edge((150,402),(150,629),(313,629))
txt(168,525,'Quantitative',15,c=gray,left=True)
txt(168,551,'constraints',15,c=gray,left=True)
a.add_patch(FancyBboxPatch((313,546),916,165,boxstyle='round,pad=0,rounding_size=12',fc='#FBFCFD',ec=blue,lw=1.2))
txt(771,578,'Evidence-constrained screening',19,True)
for x,t,u in [(471,'Numerical checks','Values and units'),(771,'Text evidence','Metric localization'),(1071,'Physical consistency','Photovoltaic efficiency')]:
 node(x,654,280,t,'#F4F8FC',u,83)
edge((1229,629),(1290,629))
node(1432,629,284,'Candidate shortlist',mint,'DOI links and evidence gaps',110)
for f,r in [('preview.png',78),('png',300),('svg',150),('pdf',150)]:fig.savefig(p/('Figure1_v3.'+f),dpi=r)

