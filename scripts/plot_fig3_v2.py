"""Figure 3. Two synthetic retrieval panels above two paired comparisons.
7.2 inches wide, common row anchors, direct labels and editable SVG text.
"""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]/'revision'
out=root/'paper'
def read(path):
 with (root/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
dense={r['model']:float(r['hit10'])*100 for r in read('dense_v3/summary.csv') if r['split']=='new'}
graph={r['method']:[float(r['recall'+k])*100 for k in ['50','100','500']] for r in read('graph_v3/metrics.csv') if r['split']=='new'}
pairs=[r for r in read('paper/paired_3_2_final.csv') if r['baseline']=='Qwen3 + GTE']
names=[r['cohort'] for r in pairs]
def arr(k):return np.array([float(r[k]) for r in pairs])
v=arr('hit_pp');lo=arr('hit_pp_lo');hi=arr('hit_pp_hi')
assert len(v)==3 and np.allclose(v,100*(arr('wins')-arr('losses'))/arr('n'))
ink='#192632';blue='#446B94';teal='#00786F';rust='#AB512A';gray='#8091A1'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#72818C','axes.linewidth':.65,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.labelpad':4})
fig=plt.figure(figsize=(7.25,4.68))
a,b,c,d=[fig.add_axes(rect) for rect in [[.205,.61,.263,.29],[.652,.61,.302,.29],[.182,.13,.286,.29],[.652,.13,.302,.29]]]
for i,(ax,title) in enumerate(zip([a,b,c,d],['Dense encoders','Candidate recall','Hit@10 gain over Qwen3 + GTE','Paired hits vs. Qwen3 + GTE'])):
 fig.text([.012,.518][i%2],[.966,.48][i//2],f'({chr(97+i)})   '+title,fontsize=10.5,weight='bold',va='center')
 ax.set_axisbelow(True);ax.grid(axis='y' if i==1 else 'x',lw=.5,color='#DFE5E9')
 ax.tick_params(length=2.5,width=.6,pad=3)
 if i!=1:ax.tick_params(axis='y',length=0,pad=5)
y=np.arange(4)[::-1]
a.set(yticks=y,yticklabels=['E5-base-v2','Qwen3-Embedding-0.6B','MatBERT (mean)','MatBERT ([CLS])'],xlim=(-2,60),xticks=[0,15,30,45,60],ylim=(-.55,3.55),xlabel='Hit@10 (%)')
for split,dy,color,mark,label in [('validation',.17,rust,'s','Validation (n = 200)'),('new',-.17,blue,'o','Synthetic (n = 500)')]:
 vals={r['model']:100*float(r['hit10']) for r in read('dense_v3/summary.csv') if r['split']==split}
 x=[vals[m] for m in ['e5','qwen_last','matbert_mean','matbert_cls']]
 a.plot(x,y+dy,ls='none',marker=mark,ms=4.6,color=color,label=label)
 for j,h in zip(y+dy,x):a.text(h+2.2,j,f'{h:.1f}',va='center',color=color,fontsize=8.5)
a.legend(loc='lower center',bbox_to_anchor=(.25,1.005),ncol=2,frameon=False,handlelength=1,handletextpad=.3,columnspacing=1.2,fontsize=8.3,borderaxespad=0)
b.set(xlim=(-.24,2.52),ylim=(49,97),xticks=[0,1,2],xticklabels=['50','100','500'],yticks=[50,60,70,80,90],ylabel='Recall (%)',xlabel='Candidate depth (K)')
for key,col,m,ls,label in [('fusion',teal,'o','-','Dual-channel'),('direct',rust,'s','--','Graph-only'),('qwen',blue,'^',':','Dense')]:
 vals=graph[key];b.plot(range(3),vals,marker=m,color=col,ls=ls,lw=1.4,ms=4.5,label=label)
 for j,n in enumerate(vals): b.text(j+(.10 if j==2 else 0),n+(0 if j==2 else (3.5 if key=='fusion' else (-4.6 if key=='qwen' else -3.9))),f'{n:.1f}',fontsize=8.5,va='center',ha='left' if j==2 else 'center',color=col,bbox=dict(fc='white',ec='none',pad=.05))
b.legend(loc='lower center',bbox_to_anchor=(.4,1.005),ncol=3,frameon=False,handlelength=1.45,handletextpad=.35,columnspacing=.85,fontsize=8.3,borderaxespad=0)
y=np.arange(3)[::-1]
for ax in (c,d):ax.set(yticks=y,yticklabels=names,ylim=(-.55,2.55))
c.set(xlim=(0,25),xticks=range(0,26,5),xlabel='Hit@10 difference (pp, 95% CI)')
c.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',color=teal,lw=1.35,capsize=3,ms=5)
for j,n in zip(y,v):c.text(n,j+.17,f'+{n:.2f}',va='bottom',ha='center',color=teal,weight='bold')
d.set(xlim=(0,90),xticks=[0,20,40,60,80],xlabel='Number of queries')
for k,dy,col,lab in [('wins',.16,teal,'Gained'),('losses',-.16,rust,'Lost')]:
 d.barh(y+dy,arr(k),height=.26,color=col,label=lab)
 for j,n in zip(y+dy,arr(k)):d.text(n+1.8,j,str(int(n)),va='center',fontsize=8.5)
d.legend(loc='lower center',bbox_to_anchor=(.52,1.0),ncol=2,frameon=False,fontsize=8.5,borderaxespad=0,handlelength=1.4,handletextpad=.45)
for suffix in ['png','pdf','svg','preview.png']:
 fig.savefig(out/('Figure3_v2.'+suffix),dpi=150 if 'preview' in suffix else 600,bbox_inches='tight',pad_inches=.055)


