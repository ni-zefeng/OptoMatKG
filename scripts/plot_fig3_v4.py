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

graph={r['method']:[float(r['recall'+k])*100 for k in ['50','100','500']] for r in read('graph_v3/metrics.csv') if r['split']=='new'}
pairs=[r for r in read('paper/paired_3_2_final.csv') if r['baseline']=='Qwen3 + GTE']
names=[r['cohort'] for r in pairs]
def arr(k):return np.array([float(r[k]) for r in pairs])
v=arr('hit_pp');lo=arr('hit_pp_lo');hi=arr('hit_pp_hi')
assert len(v)==3 and np.allclose(v,100*(arr('wins')-arr('losses'))/arr('n'))
ink='#192632';blue='#446B94';teal='#00786F';rust='#AB512A';gray='#8091A1'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#72818C','axes.linewidth':.65,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.labelpad':4})
fig=plt.figure(figsize=(7.4,5.05))
a,b,c,d=[fig.add_axes(rect) for rect in [[.089,.604,.377,.265],[.595,.604,.386,.265],[.182,.13,.286,.29],[.652,.13,.302,.29]]]
for i,(ax,title) in enumerate(zip([a,b,c,d],['Dense retrieval by encoder','Candidate recall by channel','Hit@10 gain over Qwen3 + GTE','Paired hits vs. Qwen3 + GTE'])):
 fig.text([.012,.518][i%2],[.966,.48][i//2],f'({chr(97+i)})   '+title,fontsize=10.5,weight='bold',va='center')
 ax.set_axisbelow(True);ax.grid(axis='y' if i<2 else 'x',lw=.5,color='#DFE5E9')
 ax.tick_params(length=2.5,width=.6,pad=3)
 if i>=2:ax.tick_params(axis='y',length=0,pad=5)

K=[10,50,100,200,500,1000]
models=['e5','qwen_last','bge-small-en-v1.5','all-MiniLM-L6-v2']
labels=['E5-base-v2','Qwen3-Embedding-0.6B','BGE-small-en-v1.5','all-MiniLM-L6-v2']
ranks=read('fig3_dense/ranks_v4.csv')
base={(r['split'],r['model']):r for r in read('fig3_dense/metrics.csv')}
curves={}
with (out/'Figure3_recall_v4.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['cohort','encoder','n']+['Recall@'+str(k)+' (%)' for k in K])
 for split,cohort in zip(['new','validation','retrospective','legacy_extra'],['Synthetic','Validation','Retrospective','Supplementary']):
  for m,label in zip(models,labels):
   x=np.array([int(r[m]) for r in ranks if r['split']==split])
   ref=base[split,m];assert len(x)==int(ref['n']) and x.min()>=0 and x.max()<=1000
   vK=np.array([100*((x>0)&(x<=k)).mean() for k in K])
   assert np.allclose(vK[[0,4]],100*np.array([float(ref['hit10']),float(ref['recall500'])]))
   curves[split,m]=vK;w.writerow([cohort,label,len(x)]+[round(h,6) for h in vK])
assert np.allclose(curves['new','qwen_last'][[1,2,4]],graph['qwen'])
a.set_xscale('log');a.minorticks_off()
a.set(xlim=(8,1250),xticks=K,xticklabels=[str(k) for k in K],ylim=(25,90),yticks=range(30,91,15),ylabel='Recall (%)',xlabel='Candidate depth (K, log scale)')
for m,label,col,mk,ls in zip(models,labels,[teal,blue,rust,'#72578C'],['o','s','^','D'],['-','--','-.',':']):
 a.plot(K,curves['new',m],label=label,marker=mk,mfc='white',mew=1.05,ms=4,ls=ls,lw=1.35,color=col)
a.legend(loc='lower center',bbox_to_anchor=(.48,1.01),ncol=2,frameon=False,handlelength=2,handletextpad=.36,columnspacing=1,fontsize=8.2,borderaxespad=0,labelspacing=.22)
b.set(xlim=(-.52,2.52),ylim=(0,103),xticks=[0,1,2],xticklabels=['50','100','500'],yticks=range(0,101,20),ylabel='Recall (%)',xlabel='Candidate depth (K)')
for j,(key,col,label) in enumerate([('qwen',blue,'Dense (Qwen3)'),('direct',rust,'Graph-only'),('fusion',teal,'Dual-channel')]):
 xx=np.arange(3)+(j-1)*.278
 b.bar(xx,graph[key],width=.248,color=col,label=label)
 for pos,n in zip(xx,graph[key]):b.text(pos,n+1.3,f'{n:.1f}',fontsize=8,ha='center')
b.legend(loc='lower center',bbox_to_anchor=(.49,1.05),ncol=3,frameon=False,handlelength=1.2,handletextpad=.35,columnspacing=.85,fontsize=8.3,borderaxespad=0)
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
 fig.savefig(out/('Figure3_v4.'+suffix),dpi=150 if 'preview' in suffix else 600,bbox_inches='tight',pad_inches=.055)


