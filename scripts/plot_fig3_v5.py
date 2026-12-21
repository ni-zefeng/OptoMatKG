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
fig=plt.figure(figsize=(7.65,5.28))
a,b,c,d=[fig.add_axes(rect) for rect in [[.145,.604,.318,.265],[.595,.604,.386,.265],[.66,.115,.312,.282],[.166,.115,.327,.282]]]
for i,(ax,title) in enumerate(zip([a,b,c,d],['Channel overlap at K = 500','Candidate recall by channel','Feature ablation: change in MRR@10','Hit@10 gain over Qwen3 + GTE'])):
 fig.text([.012,.518][i%2],[.966,.48][i//2],f'({chr(97+i)})   '+title,fontsize=10.5,weight='bold',va='center')
 ax.set_axisbelow(True);ax.grid(axis='y' if i<2 else 'x',lw=.5,color='#DFE5E9')
 ax.tick_params(length=2.5,width=.6,pad=3)
 if i>=2:ax.tick_params(axis='y',length=0,pad=5)


ab=read('section32_ablation/ablation.csv')
ov=next(r for r in read('section32_ablation/overlap.csv') if r['split']=='new' and r['k']=='500')
keys=['both','graph_only','dense_only','neither']
total=np.array([int(ov[k]) for k in keys]);kept=np.array([int(ov[k+'_in_fusion']) for k in keys])
a.grid(False);a.grid(axis='x',lw=.5,color='#DFE5E9')
a.set(yticks=[3,2,1,0],yticklabels=['Both channels','Graph only','Dense only','Neither'],ylim=(-.5,3.5),xlim=(0,400),xticks=[0,100,200,300,400],xlabel='Queries (synthetic cohort)')
a.barh([3,2,1,0],kept,color=teal,height=.57,label='Hit after fusion')
a.barh([3,2,1,0],total-kept,left=kept,color='#D4AF8B',height=.57,label='Miss after fusion')
for j,n in enumerate(total):a.text(n+6,3-j,str(n),va='center')
a.legend(loc='lower center',bbox_to_anchor=(.42,1.05),ncol=2,frameon=False,handlelength=1.2,handletextpad=.4,fontsize=8.5)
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

d.clear();d.grid(False)
models=['no_ranks','no_overlap','no_counts','no_scores','no_interactions','no_typed']
m=np.array([[float(r['delta_mrr']) for r in ab if r['stage']=='Final' and r['model']==tag] for tag in models])
cm=mpl.colors.LinearSegmentedColormap.from_list('change',['#edb896','#fafafa','#82c8c0'])
d.imshow(m,cmap=cm,aspect='auto',vmin=-.012,vmax=.012)
d.set(yticks=range(6),yticklabels=['Ranks','Overlap','Match counts','Typed scores','Interactions','All nine typed'],xticks=range(3),xticklabels=['Synthetic','Retrospective','Supplementary'])
d.tick_params(length=0,labelsize=8.1);d.xaxis.tick_top()
for spine in d.spines.values():spine.set_visible(False)
for (i,j),z in np.ndenumerate(m):d.text(j,i,f'{z:+.4f}',ha='center',va='center',fontsize=8.7)
d.axhline(4.5,color='white',lw=2)
d.set_xlabel('Full minus ablated model',fontsize=9)
for suffix in ['png','pdf','svg','preview.png']:
 fig.savefig(out/('Figure3_v5.'+suffix),dpi=150 if 'preview' in suffix else 600,bbox_inches='tight',pad_inches=.055)


