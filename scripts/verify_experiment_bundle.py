"""Independently reconcile workbook values with row-level ranks and freeze experiment artifacts."""
from pathlib import Path
import csv
import hashlib
import json
import math
from zipfile import ZipFile, ZIP_DEFLATED
from openpyxl import load_workbook

ROOT=Path('revision')


def file_hash(p):
    value=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            value.update(block)
    return value.hexdigest()


def main():
    w=load_workbook(ROOT/'experiment_audit.xlsx',read_only=True,data_only=True)
    sheet=w['逐条排名']
    header,*lines=list(sheet.values)
    assert len(lines)==2157
    assert len(set((k[0],k[1]) for k in lines))==2157
    assert all(isinstance(r,int) and 0<=r<=10 for row in lines for r in row[2:])
    totals=0
    for cohort,method,n,hits,rate,mrr,ndcg,*_ in w['检索对照'].iter_rows(min_row=2,values_only=True):
        col=header.index(method)
        data=[r[col] for i,r in enumerate(lines)
              if (cohort=='main' and i<2000) or (cohort=='supplementary' and i>=2000) or r[0]==cohort]
        assert len(data)==n and sum(r>0 for r in data)==hits
        assert math.isclose(hits/n,rate)
        assert math.isclose(sum(1/r for r in data if r)/n,mrr)
        if ndcg is not None:
            assert math.isclose(sum(1/math.log2(1+r) for r in data if r)/n,ndcg)
        totals+=1
    assert totals==56
    w.close()
    for name,n in [('noise_runs',600),('fault_trials',2286),('system_ablation',2000),
                   ('supplementary_runs',471),('pdf_anchors',100),('experiment_pairs',2157),
                   ('extraction_recount',132),('graph_paired',2000),('case_rankings',250)]:
        with (ROOT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            assert len(list(csv.DictReader(f)))==n,name
    inputs=[Path('kg/embeddings')/k/filename for k in ['system_index','e5_index']
             for filename in ['embeddings.npy','meta.jsonl']]
    inputs+=[Path('tests/evaluation')/f for f in ['eval_combined_benchmark_2000.jsonl','eval_combined_benchmark_1000.jsonl',
            'eval_inverse_design.jsonl','eval_requirement_new.jsonl']]
    inputs+=[Path('bge-reranker-v2-m3/model.safetensors'),Path('e5-base-v2/model.safetensors'),Path(r'D:\模型\MatSCIBERT\model.safetensors')]
    hashes={str(p):file_hash(p) for p in inputs if p.is_file()}
    (ROOT/'input_hashes.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False),encoding='utf8')
    results=[p for p in ROOT.iterdir() if p.suffix in ('.json','.npz','.csv','.xlsx') and
             'review' not in p.name and p.name not in ('graph_pdf_points.json','case_index_records.json','query_manifest.json')]
    results += [ROOT/'EXPERIMENTS_zh.md',ROOT/'case_source_audit_zh.md',ROOT/'README.md']
    scripts=['live_graph_benchmark','census_revision_graph','run_disjoint_graph','export_graph_pdf_points',
        'score_graph_revision','freeze_revision_queries','paired_graph_checks','phrase_controls','run_case_controls',
        'audit_extractor_overlap','check_pdf_anchors','gpu_revision_dense','gpu_revision_bge','diagnose_centering',
        'check_revision_index','score_revision_matrix','build_experiment_audit','verify_experiment_bundle',
        'run_revision_noise','run_revision_faults','run_article_edges','check_revision_systems','replay_bm25_revision',
        'replay_bge_revision','run_card_screening','run_system_ablation','stress_field_ranker','score_bge_revision',
        'score_dedup_revision','score_revision','replay_e5_revision','check_measurement_invariants']
    results += [Path('scripts')/(k+'.py') for k in scripts]
    results += [Path('kg')/(k+'.py') for k in ['card_screening','system_ranker','constraint_audit']]
    results += [Path('tests')/('test_'+k+'.py') for k in ['experiment_protocol','revision_stress','card_screening',
            'system_ranker','revision_dedup','revision_doi','constraint_audit']]
    digest=''.join(file_hash(p)+'  '+p.as_posix()+'\n' for p in sorted(results))
    with ZipFile(ROOT/'experiment_bundle.zip','w',ZIP_DEFLATED) as z:
        for p in results:
            z.write(p,p.as_posix())
        z.writestr('SHA256SUMS.txt',digest)
    with ZipFile(ROOT/'experiment_bundle.zip') as z:
        assert z.testzip() is None
        print(len(z.namelist()),'files,',totals,'score rows validated,',len(hashes),'input digests')


if __name__=='__main__':
    main()
