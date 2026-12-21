import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle,Rectangle,Polygon
from pathlib import Path
mpl.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'Times New Roman','mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold'})
p=Path('revision/paper')
fig=plt.figure(figsize=(16,5.48))
a=fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(548,0))
a.axis('off')
ink='#132E45'; sub='#415B70'; blue='#215790'; green='#00766F'; gold='#A75214'
bs='#EAF2FC';gs='#E3F6F2';ys='#FFF1DF';white='#FFFFFF'
def box(x,y,w,h,c,edge='none',r=12):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=c,edgecolor=edge,lw=1.2))
def tx(x,y,t,s=16,c=ink,b=False,left=False):
 a.text(x,y,t,fontsize=s+2,ha='left' if left else 'center',va='center',color=c,weight='bold' if b else 'normal')
def line(pts,c=sub,arrow=True,lw=1.7):
 x,y=zip(*pts);a.plot(x,y,color=c,lw=lw,solid_capstyle='round')
 if arrow:
  x,y=pts[-1];i,j=pts[-2];dx,dy=(1 if x>i else -1 if x<i else 0),(1 if y>j else -1 if y<j else 0)
  a.add_patch(Polygon([(x,y),(x-11*dx-5*dy,y-11*dy+5*dx),(x-11*dx+5*dy,y-11*dy-5*dx)],color=c))
def block(x,y,w,h,c,bg,title):
 box(x,y,w,h,bg,c,14)
 tx(x+w/2,y+35,title,19,c,True)
 line([(x+18,y+65),(x+w-18,y+65)],c,False,1)
block(10,10,363,228,blue,bs,'Photovoltaic records')
tx(191,110,'DOI and system ID',17)
tx(191,155,r'$V_{\mathrm{oc}}$ (V),  $J_{\mathrm{sc}}$ (mA/cm²)',18)
tx(191,201,'FF (%) and PCE (%)',17)
line([(191,239),(191,274)],blue)
block(10,275,363,263,blue,bs,'Numerical constraints')
tx(191,369,'One positive value per metric',16)
tx(191,407,'FF and PCE ≤ 100%',16)
tx(191,445,'Check query lower bounds',16)
box(32,469,319,51,blue)
tx(191,494,'All bounds satisfied',17,white,True)
line([(374,405),(420,405),(420,135),(463,135)],blue)
line([(420,405),(463,405)],blue)
a.add_patch(Circle((420,405),5,color=blue,zorder=4))
block(464,10,624,250,green,gs,'Textual evidence localization')
tx(776,109,'Match the value and unit in the source text',17)
tx(776,151,'Find the metric name or alias within ±180 characters',16)
box(488,188,576,51,green)
tx(776,214,'Text matches for all four metrics',17,white,True)
block(464,280,624,258,gold,ys,'Physical consistency assessment')
tx(776,382,'Assumed irradiance of 100 mW/cm²',17)
tx(776,428,r'$\mathrm{PCE}_{\mathrm{calc}}$ (%) = $V_{\mathrm{oc}}$ × $J_{\mathrm{sc}}$ × FF (%) / 100',18)
box(488,469,576,51,gold)
tx(776,494,r'$|\mathrm{PCE}_{\mathrm{rep}}-\mathrm{PCE}_{\mathrm{calc}}|$ ≤ 1 percentage point',17,white,True)
line([(1089,135),(1170,135),(1170,226)],green)
line([(1089,405),(1170,405),(1170,314)],gold)
a.add_patch(Circle((1170,270),43,color=ink))
tx(1170,270,'AND',17,white,True)
line([(1214,270),(1293,270)],ink)
tx(1253,249,'Pass',15,ink,True)
box(1213,10,377,126,'#F7FAFD','#91ABC1')
a.patches[-1].set_linestyle((0,(5,3)))
tx(1401,37,'Irradiance check',17,blue,True)
tx(1401,73,'Scan source text and metric',16)
tx(1401,105,'records for irradiance cues',16)
line([(1414,137),(1414,202)],blue)
a.lines[-1].set_linestyle((0,(4,3)))
tx(1436,170,'For review only',14,blue,False,True)
block(1294,203,296,335,blue,'#F5F9FD','Candidate shortlist')
for j,label in enumerate(['DOI and system ID','Normalized values','Text matches','PCE deviation','Irradiance cues']):
 tx(1442,301+50*j,label,16)
fig.canvas.draw()
assert all(fig.bbox.contains(*v) for t in a.texts for v in t.get_window_extent().get_points())
bounds=mpl.transforms.Bbox.union([v.get_window_extent() for v in a.patches+a.texts+a.lines]).transformed(fig.dpi_scale_trans.inverted()).padded(.0625)
assert next(t for t in a.texts if t.get_text()=='For review only').get_window_extent().x0-a.transData.transform((1414,170))[0]>15
for ext,dpi in [('preview.png',78),('png',300),('svg',150),('pdf',150)]:
 fig.savefig(p/('Figure5.'+ext),dpi=dpi,bbox_inches=bounds)



