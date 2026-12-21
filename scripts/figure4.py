import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle,Rectangle,Polygon
from pathlib import Path
mpl.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'Times New Roman','mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold'})
p=Path('revision/paper')
fig=plt.figure(figsize=(16,5.45))
a=fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(545,0))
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
def panel(x,y,w,h,title,desc,c,bg=white):
 box(x,y,w,h,bg,c,10)
 tx(x+w/2,y+h/2-17,title,17,c,True)
 tx(x+w/2,y+h/2+18,desc,15,ink)
def link(x,u,y,c):line([(x,y),(u,y)],c)
for y,c,bg,bd,name in [(7,blue,'#F4F8FD','#C4D5E9','Dense retrieval'),(341,green,'#F5FBFA','#B2DCD6','Graph retrieval')]:
 box(242,y,1088,196,bg,bd,16)
 tx(263,y+30,name,19,c,True,True)
 if c==blue:tx(938,y+30,'Shared encoder for profiles and queries',15,c);a.texts[-1].set_ha('right')
 cy=y+116
 for x,u in [(578,614),(810,846),(1087,1122)]:link(x,u,cy,c)
# Graph as common source
box(7,151,202,243,'#F4F8FD','#A6BED6',14)
points=[(55,205),(110,180),(158,211),(97,236),(147,259),(51,258)]
for i,j in [(0,1),(1,2),(0,3),(1,3),(2,3),(2,4),(3,4),(0,5),(3,5)]:
 line([points[i],points[j]],'#829DB4',False,1.4)
for (x,y),c in zip(points,[green,blue,gold,blue,green,gold]):
 a.add_patch(Circle((x,y),11,facecolor=c,edgecolor=white,lw=1.2,zorder=4))
tx(108,300,'System-level',17,ink,True)
tx(108,330,'knowledge graph',17,ink,True)
tx(108,368,'Neo4j',16,sub)
line([(108,151),(108,123),(261,123)],blue)
line([(108,394),(108,457),(261,457)],green)
# Dense profiles and typed labels
for y,c,bg,t,u,v in [(61,blue,bs,'System profiles','Qwen3-Embedding-0.6B','Last-token pooling + L2'),(395,green,gs,'Typed labels','Material, process,','performance')]:
 box(262,y,316,124,bg,c,10)
 tx(420,y+26,t,17,c,True)
 tx(420,y+63,u,16,ink)
 tx(420,y+96,v,16,ink)
# Visual representations of the two indexes
for y,c,t in [(61,blue,'Vector index'),(395,green,'Inverted index')]:
 box(615,y,194,124,white,c,10)
 tx(712,y+26,t,17,c,True)
for i,row in enumerate([[1,4,2,3,1,2,4],[3,1,1,4,2,4,2],[2,3,4,1,4,1,3]]):
 for j,k in enumerate(row):box(641+j*21,114+i*21,17,16,['','#DAE9FA','#95B9E1','#5589BD',blue][k],r=2)
for i,row in enumerate([[0,2,4],[1,2],[0,3,4]]):
 y=454+i*22
 box(637,y-6,32,12,green,r=2)
 line([(669,y),(786,y)],'#8EBCB2',False,1.1)
 for j in row:box(685+21*j,y-7,14,14,'#ABDED3',green,2)
panel(847,74,239,98,'Cosine similarity','Normalized vectors',blue)
panel(847,408,239,98,'Graph score','Eq. (1)',green)
panel(1123,74,188,98,'Dense list','Top 1,000',blue,bs)
panel(1123,408,188,98,'Graph list','≤ 1,000',green,gs)
# Query and output
box(262,238,238,69,ink,r=11)
tx(381,272,'User query',18,white,True);line([(500,272),(536,272)],ink,False)
line([(536,272),(536,243),(966,243),(966,173)],blue)
line([(536,272),(536,298),(966,298),(966,407)],green)
tx(750,221,'Qwen3 query embedding',16,blue)
tx(750,320,'Normalized terms and phrases',16,green)
tx(938,371,'Typed matches, rarity and word overlap',15,green);a.texts[-1].set_ha('right')

line([(1312,123),(1475,123),(1475,170)],blue)
line([(1312,457),(1475,457),(1475,374)],green)
box(1358,171,235,202,ys,'#DBAC82')
tx(1475,201,'Candidate union',17,gold,True)
tx(1475,248,r'$\mathcal{C}_d\cup\mathcal{C}_g$',22,ink)
line([(1376,277),(1575,277)],'#DBAC82',False,1)
tx(1475,307,'Merge by SysID',16,ink)
tx(1475,343,'Retain available ranks',15,ink)
fig.canvas.draw()
assert all(fig.bbox.contains(*v) for t in a.texts for v in t.get_window_extent().get_points())
for ext,dpi in [('preview.png',78),('png',300),('svg',150),('pdf',150)]:
 fig.savefig(p/('Figure4.'+ext),dpi=dpi)



