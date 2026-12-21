import csv,zipfile
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from docx import Document
from docx.shared import Inches,Pt
root=Path(__file__).resolve().parents[1]/'revision';p=root/'paper';p.mkdir(exist_ok=True)
def read(n):return list(csv.DictReader((root/'gte_v5'/f'{n}.csv').open(encoding='utf-8-sig')))
met={(r['split'],r['method']):r for r in read('metrics')}

grid={(int(r['depth']),float(r['weight'])):r for r in read('validation')}
splits=['new','retrospective','legacy_extra'];labels=['Synthetic','Retrospective','Supplementary']
blue='#496C90';green='#00796E';rust='#AD5228';ink='#172B3C'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.6,'axes.edgecolor':'#88949F'})
for si,name in enumerate(['Figure4_final']):
 fig=plt.figure(figsize=(7.45,2.72));a=fig.add_axes([.077,.225,.391,.565]);b=fig.add_axes([.598,.225,.39,.565])
 fig.text(.012,.93,'(a)   '+['GTE reranking at depth 500','Ranking combined with GTE'][si],weight='bold',fontsize=10.5)
 fig.text(.516,.93,'(b)   Validation '+['MRR@10','Hit@10 (%)'][si],weight='bold',fontsize=10.5)
 assert len(grid)==20 and all(int(grid[k]['n'])==200 for k in grid)
 assert [int(met[s,'selected']['hits'])-int(met[s,'v3']['hits']) for s in splits]==[61,34,11]
 fig.text(.792,.832,'Selected depth = 500,  LambdaMART weight = 0.25',ha='center',fontsize=8.5,color=ink)
 a.spines[['right','top']].set_visible(False);a.set_axisbelow(True);a.grid(axis='y',color='#E1E6E9',lw=.45,ls='--')
 a.tick_params(length=2.4,pad=3)
 for j,(m,lab,col) in enumerate([('v3','DC + LTR',blue),('selected','OptoMatKG',green)]):
  h=[float(met[s,m]['hit10'])*100 for s in splits]
  xx=np.arange(3)+(j-.5)*.37
  a.bar(xx,h,.34,color=col,label=lab)
  for x,z in zip(xx,h):a.text(x,z+2.4,f'{z:.2f}',ha='center',fontsize=8.3,bbox=dict(fc='white',ec='none',pad=.25))
 a.set(ylim=(0,100),ylabel='Hit@10 (%)',xticks=range(3),xticklabels=labels,xlim=(-.51,2.51))
 a.legend(loc='lower center',bbox_to_anchor=(.49,1.01),ncol=2+si,fontsize=8.5,frameon=False,handlelength=1.25,handletextpad=.4,columnspacing=1,borderaxespad=0)
 depths=[50,100,200,500];weights=[0,.25,.5,.75,1]
 h=np.array([[float(grid[k,w][['mrr10','hit10'][si]]) for w in weights] for k in depths])
 assert h[3,1]==h.max()
 b.imshow(h,cmap=mpl.colors.LinearSegmentedColormap.from_list('teal',['#F1F6F6','#98D4CB','#005B57']),aspect='auto')
 for (i,j),z in np.ndenumerate(h):
  b.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec='white',lw=1))
  b.text(j,i,f'{100*z:.1f}' if si else f'{z:.4f}',ha='center',va='center',fontsize=8.3,color='white' if z>h.min()+.76*np.ptp(h) else ink,weight='bold' if (i,j)==(3,1) else 'normal')
 b.add_patch(Rectangle((.545,2.56),.91,.88,fill=False,ec='#FFDA82',lw=1.55))
 b.spines[:].set_visible(False);b.tick_params(length=0,pad=4)
 b.set(xticks=range(5),xticklabels=['0','0.25','0.50','0.75','1.00'],yticks=range(4),yticklabels=depths,xlabel='LambdaMART weight (w)',ylabel='Reranking depth')
 for ext in ['png','pdf','svg','preview.png']:fig.savefig(p/(name+'.'+ext),bbox_inches='tight',pad_inches=.05,dpi=150 if 'preview' in ext else 600)
 plt.close(fig)
