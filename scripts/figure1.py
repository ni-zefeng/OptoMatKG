import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle,Rectangle,Polygon
from pathlib import Path
mpl.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'Times New Roman','mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold'})
p=Path('revision/paper')
fig=plt.figure(figsize=(16,6.2))
a=fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(620,0))
a.axis('off')
ink='#132E45'; sub='#415B70'; blue='#215790'; green='#00766F'; gold='#A75214'
bs='#EAF2FC';gs='#E3F6F2';ys='#FFF1DF';white='#FFFFFF'
def box(x,y,w,h,c,edge='none',r=12):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=c,edgecolor=edge,lw=1.2))
def tx(x,y,t,s=16,c=ink,b=False,left=False):
 a.text(x,y,t,fontsize=s,ha='left' if left else 'center',va='center',color=c,weight='bold' if b else 'normal')
def line(pts,c=sub,arrow=True,lw=1.7):
 x,y=zip(*pts);a.plot(x,y,color=c,lw=lw,solid_capstyle='round')
 if arrow:
  x,y=pts[-1];i,j=pts[-2];dx,dy=(1 if x>i else -1 if x<i else 0),(1 if y>j else -1 if y<j else 0)
  a.add_patch(Polygon([(x,y),(x-11*dx-5*dy,y-11*dy+5*dx),(x-11*dx+5*dy,y-11*dy-5*dx)],color=c))
def dot(x,y,r,c):
 a.add_patch(Circle((x,y),r,facecolor=c,edgecolor='white',lw=1.3,zorder=4))
def head(x,y,letter,title,c):
 box(x,y,46,38,c,r=8);tx(x+23,y+19,letter,17,white,True);tx(x+60,y+19,title,19,c,True,True)
def node(x,y,w,h,t,u,c,bg):
 box(x,y,w,h,bg,c);tx(x+w/2,y+h/2-(15 if u else 0),t,17,c,True)
 if u:tx(x+w/2,y+h/2+15,u,15,sub)

box(6,6,408,608,'#F4F8FD','#C4D5E9',16)
head(22,19,'(a)','Knowledge graph',blue)
for i in range(3):
 x=56-i*5;y=72+i*5
 box(x,y,43,50,white,blue,3)
 if i==2:
  for j in range(4):line([(x+7,y+11+j*9),(x+36,y+11+j*9)],blue,False,1)
tx(116,102,'Scientific literature',17,ink,True,True)
line([(210,128),(210,154)],blue)
node(26,155,368,56,'LLM extraction','',blue,bs)
line([(210,212),(210,241)],blue)
box(26,242,368,259,white,'#B3CAE4')
tx(210,267,'Study / DOI',17,blue,True)
line([(210,285),(210,298)],blue,False);line([(118,298),(302,298)],blue,False)
for x,k in [(118,'0'),(302,'1')]:
 line([(x,298),(x,319)],blue);box(x-74,320,148,42,blue);tx(x,341,'System '+k,16,white,True)
 for j,c in enumerate([green,blue,gold]):
  xx=x+(j-1)*53
  line([(x,362),(xx,402)],'#7393AA',False)
  dot(xx,402,12,c)
for x,y,c,t in [(54,441,green,'Material'),(233,441,blue,'Process'),(54,478,gold,'Performance')]:
 dot(x,y,8,c);tx(x+16,y,t,16,ink,False,True)
line([(210,502),(210,531)],blue)
box(26,532,368,64,blue)
tx(210,564,'210,619 systems',19,white,True)
box(428,6,1166,368,'#F5FBFA','#B2DCD6',16)
head(444,19,'(b)','Graph-enhanced retrieval',green)
box(448,106,164,72,ink);tx(530,142,'User query',17,white,True)
line([(613,142),(639,142)],green,False)
for y,t,u,h in [(100,'Dense retrieval','Qwen3-Embedding-0.6B',72),(188,'Graph retrieval','',60)]:
 line([(639,142),(639,y),(665,y)],green)
 node(666,y-h/2,322,h,t,u,green,gs)
 line([(989,y),(1116,y),(1116,142)],green,False)
 tx(1053,y-19,'≤ 1,000',15,green,True)
line([(1116,142),(1150,142)],green)
node(1151,106,421,72,'Weighted RRF','',green,gs)
line([(1361,179),(1361,254)],green)
tx(1380,216,'Top 500',16,green,True,True)
node(1151,255,421,82,'LambdaMART','',green,gs)
line([(1150,296),(1084,296)],green)
node(802,255,281,82,'GTE reranking','',green,gs)
line([(801,296),(762,296)],green)
box(448,237,313,118,green)
tx(604,260,'Final rank fusion',17,white,True)
tx(604,296,'75% GTE · 25% domain',15,white)
tx(604,332,'Top 10 systems',17,white,True)
box(428,387,1166,227,'#FFFAF4','#E9CEAD',16)
head(444,400,'(c)','Photovoltaic screening',gold)
node(448,480,204,84,'24 queries','',gold,ys)
line([(653,522),(692,522)],gold)
box(693,449,533,147,white,'#E0BE97')
for i,(t,u) in enumerate([('Thresholds',r'$V_{\mathrm{oc}}$, $J_{\mathrm{sc}}$, FF, PCE'),('Text evidence','Value, unit, metric'),('Consistency','PCE residual')]):
 y=474+i*48
 dot(717,y,6,gold);tx(735,y,t,16,gold,True,True);tx(942,y,u,16,ink,False,True)
 if i<2:line([(711,y+24),(1208,y+24)],'#EFDCC7',False,1)
line([(1227,522),(1266,522)],gold)
box(1267,460,305,124,gold)
tx(1419,485,'Candidate review',17,white,True);tx(1419,522,'Eligible systems',16,white);tx(1419,559,'Evidence gaps',16,white)
fig.canvas.draw()
assert all(fig.bbox.contains(*pt) for t in a.texts for pt in t.get_window_extent().get_points())
for ext,dpi in [('svg',150),('pdf',150),('png',300),('preview.png',78)]:
 fig.savefig(p/('Figure1.'+ext),dpi=dpi)


