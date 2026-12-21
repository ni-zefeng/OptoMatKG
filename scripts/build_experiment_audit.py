"""Build a numeric audit workbook without touching manuscript files."""
from pathlib import Path
import csv,json
import numpy as np
from openpyxl import Workbook,load_workbook
from openpyxl.styles import PatternFill,Font,Alignment
from openpyxl.utils import get_column_letter

OUT=Path('revision')
def load(name):
    return json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))


def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def add(wb,title,header,values,widths=(),pct=()):
    s=wb.create_sheet(title)
    s.append(header)
    for row in values:
        assert len(row)==len(header),(title,row)
        s.append(row)
    s.freeze_panes='B2'
    s.auto_filter.ref=s.dimensions
    s.sheet_view.showGridLines=False
    for j,label in enumerate(header,1):
        s.column_dimensions[get_column_letter(j)].width=widths[j-1] if j<=len(widths) else max(16,2*len(label)+3)
    for i,row in enumerate(s,1):
        s.row_dimensions[i].height=42 if title=='说明' else (32 if i==1 else 22)
        for j,c in enumerate(row,1):
            c.font=Font(name='Microsoft YaHei',size=10,bold=i==1,color='FFFFFF' if i==1 else '13324C')
            c.fill=PatternFill('solid',fgColor='17496A' if i==1 else ('E6F5F4' if i%2==0 else 'F5F8FA'))
            c.alignment=Alignment(vertical='center',wrap_text=True)
            if i>1 and j in pct:
                c.number_format='0.00%'
            elif isinstance(c.value,float):
                c.number_format='0.0000'
    return s


def main():
    wb=Workbook()
    wb.remove(wb.active)
    add(wb,'说明',['OptoMatKG','实验口径与限制'],[
        ['主集','2,000 条历史查询，含 1,500 条模板查询。全部是开发数据，不能代替科研人员独立编写的问题。'],
        ['补测','按 DOI 和规范化文本排除主集及补测内重复项。143 + 7 + 7 条来自旧文件，不能视为从未使用的盲测集。'],
        ['目标系统','每次返回 10 张卡片。DOI 和系统后缀均匹配才算系统命中。排名为 0 表示前 10 未找到。'],
        ['字段','BM25 前 50 张卡片，性能和工艺短语加分，不限制同文献系统数。字段名称不代表达到数值门槛。'],
        ['图谱','字段分数加 0.5 倍材料、属性、测量、结构名称命中数。用本机 Neo4j test0915 只读查询。'],
        ['统计','按规范化查询文本分组，5,000 次配对 bootstrap。精确 McNemar p 值未校正，多组比较只作探索。'],
        ['抽取','同一历史自动评判的总计与分类和不一致。没有可复核的原文 729 TP 证据，不能直接引用原稿 F1。'],
        ['证据','数值规则、PDF 锚点和扰动不等于专家标注。人工评价已暂缓。'],
        ['耗时','在线路径计时包含 BM25、字段匹配、Neo4j 和排序，不含 GPU 基线、LLM、UI 与数值审计。'],
    ],[24,100])
    data=load('experiment_scores')
    graph=load('graph_results')
    sup=rows('supplementary_runs')
    supp=[r for r in sup if r['repeat']=='0']
    assert len(supp)==157
    sm=[]
    for k in ['main','first500','later1500','supplementary','eval_combined_benchmark_1000','eval_requirement_new','eval_inverse_design']:
        for name,v in data[k].items():
            sm.append([k,name,v['n'],v['hits'],v['hit10'],v['mrr10'],v['ndcg10'],v['doi10'],v['unique10']])
        if k in ('main','first500','later1500'):
            vals=graph[{'main':'all','first500':'first500','later1500':'later1500'}[k]]['graph']
            sm.append([k,'fields+graph',v['n'],vals['hits'],vals['hits']/v['n'],vals['mrr'],None,None,None])
        else:
            z=[int(r['graph']) for r in supp if k=='supplementary' or r['file']==k]
            h=sum(i>0 for i in z)
            sm.append([k,'fields+graph',len(z),h,h/len(z),sum(1/i for i in z if i)/len(z),None,None,None])
    add(wb,'检索对照',['数据集','方法','数量','系统命中数','系统 Hit@10','系统 MRR@10','系统 nDCG@10','论文 Hit@10','平均 DOI 数'],sm,[36,23],(5,8))
    add(wb,'配对检验',['数据集','比较','新增','丢失','命中率变化','下界','上界','MRR 变化','下界','上界','p 未校正'],
        [[cohort,name,x['wins'],x['losses'],x['hit_delta'],*x['hit_ci'],x['mrr_delta'],*x['mrr_ci'],format(x['unadjusted_p'],'.5g')] for cohort,rec in load('graph_paired_stats').items() for name,x in rec.items()],[20,26],(5,6,7))
    add(wb,'关系消融',['变体','系统命中数','系统 Hit@10','MRR@10','新增对字段','丢失对字段'],
        [[k,x['hits'],x['hits']/2000,x['mrr'],x['wins'],x['losses']] for k,x in graph['all'].items()],[26],(3,))
    add(wb,'图谱对基线',['范围','对比方法','图谱新增','图谱丢失','命中率差','下界','上界','MRR 差','下界','上界','p 未校正'],
        [[k,m,x['wins'],x['losses'],x['hit_delta'],*x['hit_ci'],x['mrr_delta'],*x['mrr_ci'],format(x['unadjusted_p'],'.5g')] for k,methods in load('graph_contrasts').items() for m,x in methods.items()],[24,20],(5,6,7))
    add(wb,'词组对照',['范围','方法','命中数','MRR','字段排序新增','字段排序丢失','命中差异 p'],
        [[cohort,k,x['hits'],x['mrr'],x['field_diff']['wins'],x['field_diff']['losses'],format(x['field_diff']['unadjusted_p'],'.5g')] for cohort,items in load('phrase_controls').items() if cohort!='diagnostics' for k,x in items.items()],[20,24])
    add(wb,'向量诊断',['模型','中心化','数据集','查询数','系统命中数','首位不同卡片数'],
        [[model,mode,k,v['n'],v['hits'],v['unique_first']] for model in ['e5','matsci'] for mode in ['document','separate'] for k,v in load(model+'_centering')[mode].items()],[20,22])
    a,b=graph['timing_p50_p95_ms']
    u,v=graph['supplementary_latency_p50_p95_ms']
    add(wb,'运行时间',['数据集','计时段','P50 毫秒','P95 毫秒'],
        [['主集 2000',k,i,j] for k,i,j in zip(['BM25','字段提取','图数据库','图特征及排序','合计'],a,b)]+
        [['补测 157 × 3',k,i,j] for k,i,j in zip(['BM25','累计到字段排序','累计到图谱排序'],u,v)],[20,32])
    c=load('graph_census')
    add(wb,'图谱计数',['口径','名称','实际数量'],[[t,k,n] for t in ['labels','relations'] for k,n in c[t].items() if n]+
        [['total',k,c[k]] for k in ['nodes','edges','orphan_studies','graph_only_ids','index_only_ids']],[22,36,20])
    add(wb,'抽取复算',['模型','统计范围','TP','FP','FN','自动 F1'],
        [[m,k,v['tp'],v['fp'],v['fn'],v['f1']] for m,x in load('extraction_recount').items() for k,v in x.items()],[26,25])
    add(wb,'抽取重合度',['模型 A','模型 B','键','交集','并集','Jaccard'],
        [[r['model_a'],r['model_b'],r['key'],int(r['intersection']),int(r['union']),float(r['jaccard'])] for r in rows('extractor_overlap')],[25,25,20])
    add(wb,'原文定位',['编号','DOI 文件标识','类别','第一解析器页码','第二解析器页码','其他论文命中数'],
        [[int(r['record']),r['doi'],r['type'],r['mupdf_pages'],r['pdfminer_pages'],int(r['other_papers_matching'])] for r in rows('pdf_anchors')],[12,33,21,30,30])
    add(wb,'受控错误',['条件','样本量','原判定数','原通过数','错误转通过','核对后判定数','核对后通过数'],
        [[k,x['n'],x['baseline_decided'],x['baseline_accepted'],x['baseline_flips_to_pass'],x['guard_decided'],x['guard_accepted']] for k,x in load('fault_summary').items()],[26])
    noise=load('noise_summary')
    add(wb,'扰动',['扰动','选择概率','分值改变比例','命中率','跨种子标准差','MRR@10'],
        [[m,float(k),x['changed_bonus_fraction'],x['hit10'],x['hit_sd'],x['mrr10']] for m in ('erase','sibling') for k,x in noise[m].items()],pct=(2,3,4,5))
    add(wb,'阈值筛查',['任务','排序','低于阈值或达标','违反','缺失','不可比较','冲突'],
        [[k,m,*[v.get(t,0) for t in ['satisfied','violated','missing','incomparable','conflict']]] for k,x in load('case_controls')['probes'].items() for m,v in x.items()],[24,20])
    main_graph={r['id']:int(r['graph']) for r in rows('graph_paired')}
    ext={(r['file'],r['line']):int(r['graph']) for r in supp}
    pairs=rows('experiment_pairs')
    assert len(pairs)==2157
    def one(r):
        k=r['cohort']
        g=main_graph[r['id']] if k in ('first500','later1500') else ext[k,r['id']]
        return [k,r['id'],*[v if v<=10 else 0 for v in [int(r[m+'_system_rank']) for m in data['main']]],g]
    add(wb,'逐条排名',['数据集','编号或原文件行',*data['main'],'fields+graph'],[one(r) for r in pairs],[36,22])
    p=OUT/'experiment_audit.xlsx'
    wb.save(p)
    check=load_workbook(p,read_only=True)
    assert check['逐条排名'].max_row==2158
    print(p,check.sheetnames)

if __name__=='__main__':
    main()
