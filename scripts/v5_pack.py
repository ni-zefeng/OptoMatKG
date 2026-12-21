"""Produce archival tables and camera-ready vector plots from verified results."""
import csv,hashlib,json,zipfile,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
out=Path('revision/gte_v5')
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
groups={'new':'Synthetic (500)','retrospective':'Retrospective (300)','legacy_extra':'Supplementary (157)'}
colors=['#12675B','#3058A0','#B54B1D']
depth=read('depths')
m=read('metrics')
p=read('primary')
queries=read('queries')
assert len(queries)==1157
for row in m:
    a=[int(r[row['method']]) for r in queries if r['split']==row['split']]
    assert len(a)==int(row['n']) and sum(1<=v<=10 for v in a)==int(row['hits'])
    assert abs(sum(1/v for v in a if 1<=v<=10)/len(a)-float(row['mrr10']))<1e-10
for r in p:
    t={v['method']:v for v in m if v['split']==r['split']}
    assert int(t['selected']['hits'])-int(t['qwen_gte']['hits'])==int(r['wins'])-int(r['losses'])
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,axes=plt.subplots(1,2,figsize=(7.2,3.35))
for j,(key,title) in enumerate([('hit10','a   Hit@10 (%)'),('mrr10','b   MRR@10')]):
    ax=axes[j]
    ax.set_title(title,loc='left',fontsize=11,weight='bold')
    for (k,label),color,sym in zip(groups.items(),colors,['o','s','^']):
        a=[r for r in depth if r['split']==k and float(r['weight'])==.25]
        assert len(a)==4
        ax.plot(range(4),[float(r[key])*(100 if j==0 else 1) for r in a],marker=sym,c=color,label=label,lw=1.7,markersize=5)
    ax.set_xticks(range(4),[50,100,200,500])
    ax.tick_params(length=0,pad=5)
    ax.set_xlabel('Candidates reranked')
    ax.grid(axis='y',color='#DFE4EA')
    ax.set_axisbelow(True)
    ax.margins(.09,.16)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=8.5)
fig.tight_layout(rect=(0,.11,1,1),w_pad=2)
fig.savefig(out/'depth.pdf',bbox_inches='tight')
fig.savefig(out/'depth.png',dpi=300,bbox_inches='tight')
wb=Workbook()
wb.remove(wb.active)
for name in ['metrics','primary','ablation','depths','subgroups','paired','validation','timing','errors','queries']:
    sheet=wb.create_sheet(name)
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        for i,row in enumerate(csv.reader(f)):
            if i:
                for j,v in enumerate(row):
                    try:row[j]=float(v)
                    except ValueError:pass
            sheet.append(row)
    for cell in sheet[1]:
        sheet.column_dimensions[cell.column_letter].width=54 if cell.value in ('query','gold','top10') else 20
        cell.font=Font(color='FFFFFF',bold=True)
        cell.fill=PatternFill('solid',fgColor='144761')
    sheet.auto_filter.ref=sheet.dimensions
    sheet.freeze_panes='C2'
    for row in sheet.iter_rows(min_row=2):
        for c in row:
            if c.data_type=='f':c.data_type='s'
            if isinstance(c.value,float) and not c.value.is_integer():c.number_format='0.00000' if sheet.cell(1,c.column).value not in ('p_hit','holm_hit') else '0.00E+00'
wb.save(out/'results.xlsx')
assert load_workbook(out/'results.xlsx',read_only=True)['queries'].max_row==1158
files=[p for p in out.iterdir() if p.suffix in ('.csv','.xlsx','.md','.json','.npy','.npz','.pdf','.png','.tex')]+list(Path('scripts').glob('v5_*.py'))
files+=[Path('scripts/dense_v3.py'),Path('revision/holdout_v1/lock.json'),Path('revision/rerank_extra/gte.json')]
with zipfile.ZipFile('revision/gte_v5.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('manifest.json',json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
with zipfile.ZipFile('revision/gte_v5.zip') as z:assert z.testzip() is None
