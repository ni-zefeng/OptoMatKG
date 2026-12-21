from pathlib import Path
import csv,json,collections
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
mpl.rcParams.update({'font.family':'Times New Roman','font.size':8.5,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.55,'text.color':'#172D40','xtick.color':'#314457','ytick.color':'#172D40'})
r=Path('revision');p=r/'paper'
g=json.loads((r/'graph_census.json').read_text(encoding='utf-8-sig'))
def read(f):
 with (r/f).open(encoding='utf-8-sig') as h:yield from csv.DictReader(h)
pairs=sorted(read('science_audit/complete_pairs.csv'),key=lambda x:-int(x['flat']))
cnt=collections.Counter(int(x['level']) for x in read('raw_audit/anchors.csv'))
N=sum(cnt.values())
assert N==120358 and cnt[1]+cnt[2]==63883 and cnt[2]==27404
nodes={k:v for k,v in g['labels'].items() if v}
rels=g['relations'].copy();extra=rels.pop('HAS_COMPONENT')
assert sum(nodes.values())==g['nodes'] and sum(rels.values())+extra==g['edges'] and len(rels)==10
fig=plt.figure(figsize=(7.09,5.12))
blue='#4879A8'; teal='#258477';orange='#B15B24'
out=[]
def panel(x,y,w,h,title,xx,yy):
 a=fig.add_axes([x,y,w,h]);fig.text(xx,yy,title,fontsize=10.3,weight='bold',va='top')
 for k in ['top','right','left']:a.spines[k].set_visible(False)
 a.spines['bottom'].set_color('#8393A0')
 a.tick_params(axis='both',length=0,pad=3)
 a.set_axisbelow(True);a.grid(axis='x',color='#DDE5E9',linewidth=.5)
 return a
for j,(data,c,title,x,left) in enumerate([(nodes,blue,'(a)  Nodes by entity class',.143,.008),(rels,teal,'(b)  Edges by core relation type',.665,.507)]):
 a=panel(x,.552,.338 if not j else .326,.372,title,left,.987)
 items=sorted(data.items(),key=lambda t:-t[1])
 a.set(xlim=(0,1080000),ylim=(len(items)-.42,-.58))
 a.set_xticks([0,300000,600000,900000],['0','300k','600k','900k'])
 a.set_yticks(range(len(items)),[k for k,v in items],fontsize=8 if not j else 7.4)
 for i,(k,v) in enumerate(items):
  a.barh(i,v,height=.6,color=c)
  a.text(v+17000,i,f'{v:,}',va='center',fontsize=8)
  out.append(['ab'[j],k,v,''])
a=panel(.136,.075,.348,.292,'(c)  Field pairs by aggregation level',.008,.475)
a.set(xlim=(0,232000),ylim=(2.48,-.53))
a.set_xticks([0,50000,100000,150000,200000],['0','50k','100k','150k','200k'])
names=['Material–\nstructure','Material–\nprocess','Process–\nstructure']
a.set_yticks(range(3),names)
fig.legend(handles=[Patch(color=blue,label='Publication'),Patch(color=teal,label='System')],loc='center',bbox_to_anchor=(.264,.404),ncol=2,frameon=False,handlelength=1.2,columnspacing=1.5)
for i,z in enumerate(pairs):
 assert int(z['flat'])-int(z['same'])==int(z['unsupported'])
 for off,k,c in [(-.183,'flat',blue),(.183,'same',teal)]:
  v=int(z[k]);a.barh(i+off,v,height=.30,color=c)
  a.text(v+3800,i+off,f'{v:,}',va='center',fontsize=8)
  out.append(['c',z['fields']+' / '+k,v,''])
a.text(139000,.195,'−53.57%',color=orange,weight='bold',fontsize=8.3,va='center')
a=panel(.659,.075,.332,.292,'(d)  Textual evidence by record',.507,.475)
fig.text(.507,.404,f'{N:,} numerical records · mutually exclusive levels',va='center',fontsize=8.4)
a.set(xlim=(0,72),ylim=(2.48,-.53))
a.set_xticks([0,20,40,60],['0%','20%','40%','60%'])
desc=['No value–unit\nmatch','Value and\nunit only','Value, unit and\nmetric name']
a.set_yticks(range(3),desc)
for i,c in enumerate(['#8492A1',blue,teal]):
 v=cnt[i];q=100*v/N
 a.barh(i,q,height=.49,color=c)
 a.text(q+1,i,f'{v:,} ({q:.2f}%)',fontsize=8,va='center')
 out.append(['d',desc[i].replace('\n',' '),v,round(q,4)])
fig.canvas.draw()
for a in fig.axes:
 for t in [*a.texts,*a.get_yticklabels(),*a.get_xticklabels()]:
  if not all(fig.bbox.contains(*v) for v in t.get_window_extent().get_points()):print('edge',t.get_text())
with (p/'Figure2_data.csv').open('w',encoding='utf-8-sig',newline='') as h:
 w=csv.writer(h);w.writerow(['Panel','Category','Count','Percent']);w.writerows(out)
for ext,dpi in [('preview.png',150),('png',600),('svg',150),('pdf',150)]:
 fig.savefig(p/('Figure2.'+ext),dpi=dpi)
