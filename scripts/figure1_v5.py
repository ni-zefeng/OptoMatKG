from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon
mpl.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none','pdf.fonttype':42})
p=Path('revision/paper')
fig=plt.figure(figsize=(15.8,5.2))
a=fig.add_axes([0,0,1,1],xlim=(0,1580),ylim=(520,0))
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
def block(x,y,w,h,lines,c):
 a.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=10',fc=c,ec='#8797A4',lw=1))
 for j,s in enumerate(lines):
  txt(x,y+(j-(len(lines)-1)/2)*33,s,18 if not j else 16,c='#152835' if not j else '#304355')
block(139,72,246,82,['Scientific literature'],sky)
block(139,201,246,82,['LLM extraction'],sky)
block(139,363,246,134,['System-level','knowledge graph','DOI + system ID'],mint)
edge((139,113),(139,160));edge((139,242),(139,296))
block(480,104,302,154,['System profiles','Qwen3-Embedding-0.6B','Dense retrieval'],sky)
block(480,260,190,70,['User query'],peach)
block(480,416,302,154,['Neo4j graph','Typed labels','Graph retrieval'],mint)
edge((262,363),(295,363),(295,104),(329,104))
edge((262,363),(295,363),(295,416),(329,416))
edge((480,225),(480,181));edge((480,295),(480,339))
block(778,260,216,116,['Weighted RRF','Top 500'],yellow)
edge((631,104),(778,104),(778,202))
edge((631,416),(778,416),(778,318))
block(1080,82,248,102,['LambdaMART','Domain ranking'],lilac)
block(1080,260,248,100,['GTE','Cross-encoder'],lilac)
block(1080,438,248,102,['Final rank fusion'],yellow)
edge((886,260),(920,260),(920,82),(956,82))
edge((1080,133),(1080,210));edge((1080,310),(1080,387))
txt(1123,350,'75%',16,c=gray)
edge((994,133),(994,167),(946,167),(946,438),(956,438))
txt(905,356,'25%',16,c=gray)
block(1440,438,248,102,['Ranked candidate','systems'],mint)
edge((1204,438),(1316,438))
block(1440,251,248,182,['Screening','Numerical limits','Text evidence','PCE consistency'],'#FAF6E9')
edge((1440,387),(1440,342))
block(1440,73,248,102,['Shortlist','DOI-linked records'],sky)
edge((1440,160),(1440,124))
for f,r in [('preview.png',85),('png',300),('svg',150),('pdf',150)]:fig.savefig(p/('Figure1_v5.'+f),dpi=r)

