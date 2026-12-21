from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon
mpl.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none','pdf.fonttype':42})
p=Path('revision/paper')
fig=plt.figure(figsize=(16,9))
a=fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(900,0))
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
def rule(y):
 a.plot([25,1575],[y,y],lw=.85,color='#A6B2BF')
def title(y,s,t):
 txt(30,y,s,20,True,left=True)
 a.text(1565,y,t,fontsize=16,color=gray,ha='right',va='center',style='italic')
title(32,'(a)   Knowledge graph construction','9 entity classes and 10 core relation types')
node(138,114,214,'Scientific literature',sky)
node(138,275,214,'LLM extraction','white','Structured records',90)
edge((138,146),(138,230))
edge((246,275),(282,275),(282,114),(328,114))
for n in [(414,114,170,'Study',sky),(414,275,170,'Process',mint),(738,114,182,'System',pink),(738,220,182,'Material',peach),(1038,114,224,'Performance',yellow),(1038,220,224,'Property','#E3F2FC'),(1038,326,224,'Structure','#D5F3F1'),(1410,220,276,'Measurement',lilac),(1410,326,276,'Characterization','#FADADA')]:node(*n)
edge((499,114),(647,114));edge((414,146),(414,243));edge((499,275),(565,275),(565,138),(647,138))
edge((738,146),(738,188));edge((829,114),(926,114));edge((829,220),(926,220))
edge((738,252),(738,326),(926,326));edge((1038,294),(1038,252))
edge((1150,114),(1410,114),(1410,188));edge((1150,220),(1272,220));edge((1410,252),(1410,294))
rule(387)
title(421,'(b)   Graph-enhanced retrieval','Full index of 210,619 systems')
node(113,554,166,'User query',sky)
node(426,497,340,'Dense retrieval',sky,'Qwen3-Embedding-0.6B',82)
node(426,611,340,'Graph retrieval',mint,'Typed label matching',82)
for y in (497,611):
 edge((196,554),(224,554),(224,y),(256,y))
 a.plot([596,655,655],[y,y,554],lw=1.45,color=blue)
edge((655,554),(689,554))
node(787,554,196,'Weighted RRF',yellow,'Weights 1 and 2',90)
node(1103,497,258,'LambdaMART',peach,'13 ranking features',82)
node(1103,611,258,'GTE reranker',lilac,'Cross-encoder',82)
for y in (497,611):
 edge((885,554),(934,554),(934,y),(974,y))
 a.plot([1232,1270,1270],[y,y,554],lw=1.45,color=blue)
txt(925,470,'Top 500',13,c=gray)
edge((1270,554),(1308,554))
node(1436,554,256,'Final rank fusion',pink,'Top 10 systems',90)
rule(682)
title(716,'(c)   Photovoltaic screening','Separate evaluation on 555 systems')
for x,w,s,col,u in [(160,260,'24 screening queries',sky,'1–4 lower bounds'),(480,282,'Numerical constraints',yellow,'Voc, Jsc, FF and PCE'),(800,266,'Text evidence',mint,'Value, unit and metric'),(1120,282,'Consistency check',lilac,'PCE at 100 mW/cm²'),(1440,254,'Candidate review',pink,'Evidence gaps')]:
 node(x,815,w,s,col,u,100)
for x,y in [(290,339),(621,667),(933,979),(1261,1313)]:edge((x,815),(y,815))
for f,r in [('preview.png',76),('png',300),('svg',150),('pdf',150)]:fig.savefig(p/('Figure1_v2.'+f),dpi=r)
