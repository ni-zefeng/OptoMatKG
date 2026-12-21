from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon
mpl.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none','pdf.fonttype':42})
p=Path('revision/paper')
fig=plt.figure(figsize=(9,13.4))
a=fig.add_axes([0,0,1,1],xlim=(0,900),ylim=(1340,0))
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
for y,t,c in [(45,'Scientific literature',sky),(132,'LLM-based extraction',sky),(219,'System-level knowledge graph',mint),(636,'Weighted reciprocal rank fusion',yellow),(731,'LambdaMART ranking',lilac),(826,'GTE cross-encoder',lilac),(921,'Final rank fusion',yellow),(1016,'Ranked candidate systems',mint)]:
 node(450,y,394,t,c,h=56)
 if y in [45,132]:edge((450,y+28),(450,y+59))
 if y in [636,731,826,921]:edge((450,y+28),(450,y+67))
for x,col,items in [(220,sky,['System profiles','Qwen3-Embedding-0.6B','Dense retrieval']),(680,mint,['Neo4j graph','Typed labels','Graph retrieval'])]:
 edge((450,247),(450,275),(x,275),(x,303))
 for i,t in enumerate(items):
  y=331+95*i
  node(x,y,294,t,col,h=56)
  if i<2:edge((x,y+28),(x,y+67))
 a.plot([x,x,450],[549,578,578],color=blue,lw=1.45)
edge((450,578),(450,608))
node(450,521,128,'User query',peach,h=56)

edge((386,521),(367,521))
edge((514,521),(533,521))
txt(475,684,'Top 500',14,c=gray,left=True)
edge((647,731),(700,731),(700,921),(647,921))
txt(715,820,'Domain rank',15,c=gray,left=True)
txt(715,848,'(25%)',14,c=gray,left=True)
txt(464,874,'GTE rank (75%)',14,c=gray,left=True)
edge((450,1044),(450,1082))
node(450,1132,804,'Evidence-constrained screening','#F9F7EF','Numerical constraints     •     Textual evidence     •     Physical consistency',100)
edge((450,1182),(450,1218))
node(450,1270,480,'Candidate shortlist',sky,'DOI-linked records and evidence gaps',104)
for f,r in [('preview.png',73),('png',300),('svg',150),('pdf',150)]:fig.savefig(p/('Figure1_v4.'+f),dpi=r)

