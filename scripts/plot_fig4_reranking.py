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
ab={(r['split'],r['method']):r for r in read('ablation')}
grid={(int(r['depth']),float(r['weight'])):r for r in read('validation')}
splits=['new','retrospective','legacy_extra'];labels=['Synthetic','Retrospective','Supplementary']
blue='#496C90';green='#00796E';rust='#AD5228';ink='#172B3C'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.6,'axes.edgecolor':'#88949F'})
for si,name in enumerate(['Figure4_reranking','FigureS1_reranking']):
 fig=plt.figure(figsize=(7.45,2.72));a=fig.add_axes([.077,.225,.391,.565]);b=fig.add_axes([.598,.225,.39,.565])
 fig.text(.012,.93,'(a)   '+['GTE reranking on 500 candidates','Ranking combined with GTE'][si],weight='bold',fontsize=10.5)
 fig.text(.516,.93,'(b)   Validation '+['MRR@10','Hit@10 (%)'][si],weight='bold',fontsize=10.5)
 a.spines[['right','top']].set_visible(False);a.set_axisbelow(True);a.grid(axis='y',color='#DCE3E6',lw=.5)
 a.tick_params(length=2.4,pad=3)
 if not si:
  for j,(m,lab,col) in enumerate([('v3','DC + LTR',blue),('selected','OptoMatKG',green)]):
   h=[float(met[s,m]['hit10'])*100 for s in splits]
   xx=np.arange(3)+(j-.5)*.37
   a.bar(xx,h,.34,color=col,label=lab)
   for x,z in zip(xx,h):a.text(x,z+1.5,f'{z:.2f}',ha='center',fontsize=8.3)
  a.set(ylim=(0,100),ylabel='Hit@10 (%)',xticks=range(3),xticklabels=labels,xlim=(-.51,2.51))
 else:
  for j,(m,lab,col,mk) in enumerate([('fusion_prior','Initial rank',rust,'s'),('rank_only_prior','4 features',blue,'^'),('typed_prior','13 features',green,'o')]):
   h=[float(ab[s,m]['mrr10']) for s in ['validation']+splits]
   a.scatter(np.arange(4)+(j-1)*.16,h,s=22,marker=mk,c=col,label=lab)
  a.set(ylabel='MRR@10',xticks=range(4),xticklabels=['Validation']+labels,xlim=(-.47,3.55),ylim=(.58,.69))
  a.tick_params(axis='x',labelsize=8.1,rotation=15)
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
text=[
'Dual-channel retrieval increased Recall@500 over Qwen3 alone from 72.00% to 92.67% on retrospective queries and from 71.34% to 91.08% on supplementary queries (Table S11a). With the same 500 dual-channel candidates per query, combining GTE and LambdaMART rankings increased Hit@10 over LambdaMART alone by 12.20, 11.33 and 7.01 percentage points on the synthetic, retrospective and supplementary cohorts, respectively (Figure 4a). On synthetic queries, the full pipeline recovered three more targets than GTE alone (429 vs. 426). The paired difference was inconclusive (exact McNemar p = 0.375 before correction and Holm-adjusted p = 1.000 across 12 comparisons, Table S9).',
'Before GTE reranking, the 13-feature LambdaMART model achieved higher validation MRR@10 (0.5398) than the four-feature model (0.5077) and the initial fusion ranking (0.4448). We therefore used the 13-feature model to evaluate 20 configurations on 200 validation queries. We varied the reranking depth (50, 100, 200 or 500) and the LambdaMART weight w (0, 0.25, 0.50, 0.75 or 1.00), assigning GTE a weight of 1 − w. The configuration selected by validation MRR@10 (depth 500, w = 0.25) also achieved the highest validation Hit@10 (83.50%). At this depth, MRR@10 reached 0.6213, compared with 0.5943 for GTE alone and 0.5398 for LambdaMART alone (Figure 4b, Figure S1b and Table S11c).',
'The learned ranking offered no clear advantage over the initial fusion ranking on synthetic queries when each was combined with GTE. The simpler configuration recovered two more targets (431 vs. 429, 86.20% vs. 85.80%). The MRR@10 difference favoring the learned ranking was 0.0054 (95% paired bootstrap CI [−0.0024, 0.0134], Figure S1a and Table S11b).']
cap='Figure 4. GTE reranking and parameter selection. (a) Hit@10 for LambdaMART alone (DC + LTR) and its weighted rank fusion with GTE (OptoMatKG) on identical candidate pools. (b) Validation MRR@10 across reranking depths and LambdaMART weights. The outline marks the selected configuration.'
d=Document();s=d.sections[0];s.left_margin=s.right_margin=Inches(.72);d.styles['Normal'].font.name='Times New Roman';d.styles['Normal'].font.size=Pt(11)
d.add_heading('3.3 Reranking ablation and parameter sensitivity',2)
import re
intro,gridtext=text[1].split('We therefore used the 13-feature model to evaluate ')
text=[text[0],intro+'We therefore selected the 13-feature model for parameter tuning. '+text[2],'We evaluated '+gridtext]
for t in text:
 a=d.add_paragraph()
 for part in re.split(r'\b(w|p)\b',t):a.add_run(part).italic=part in ['w','p']
d.add_picture(str(p/'Figure4_reranking.png'),width=Inches(7));d.add_paragraph(cap)
d.save(p/'Section_3_3_Figure4.docx')
d=Document(p/'Table_S11_reranking.docx')
d.add_page_break();d.add_picture(str(p/'FigureS1_reranking.png'),width=Inches(7))
d.add_paragraph('Figure S1. Alternative rankings and validation sensitivity. (a) MRR@10 for GTE combined with the initial dual-channel fusion rank or a LambdaMART rank using four or 13 features. The GTE weight was 0.75 at depth 500. (b) Validation Hit@10 (%) for all 20 configurations. The outline marks the configuration selected by validation MRR@10.')
d.save(p/'SI_FigureS1_TableS11.docx')
with zipfile.ZipFile(p/'Figure4_S1_source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [Path(__file__),p/'Table_S11_reranking.docx',*[root/'gte_v5'/(n+'.csv') for n in ('validation','metrics','ablation')],*p.glob('Figure4_reranking.*'),*p.glob('FigureS1_reranking.*')]:z.write(f,f.relative_to(root.parent))
