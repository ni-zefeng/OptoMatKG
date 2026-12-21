"""
PyCharm 直接运行：完整 500 条查询评测 Ours (b3)

⚠️ 注意：
- 会跑很长时间（预计 1-2 小时），因为每条查询要对 50 个候选做交叉编码
- 首次运行会下载 BGE-reranker-v2-m3 模型（如果本地没有）
- 确保 Neo4j 数据库已启动

等同于命令行：
python tests/evaluation/run_baseline_comparison.py --methods b3 --topk 10
"""

import sys
from pathlib import Path
from datetime import datetime

# 确保项目根目录在 sys.path 里
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 模拟命令行参数
sys.argv = [
    "run_baseline_comparison.py",
    "--methods", "b3",          # 只跑 Ours (OptoMatKG)
    "--topk", "10",             # Top-10 召回
    # 完整 500 条：不加 --limit 参数
]

# 导入并运行主函数
from tests.evaluation.run_baseline_comparison import main

if __name__ == "__main__":
    print("=" * 70)
    print("完整评测 Ours (OptoMatKG) - 500 条查询")
    print("=" * 70)
    print()
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("⚠️  这会花很长时间，请耐心等待...")
    print("   可以通过日志查看进度：Running b3 on Q001, Q002, ...")
    print()
    
    start = datetime.now()
    exit_code = main()
    elapsed = (datetime.now() - start).total_seconds()
    
    print()
    print("=" * 70)
    if exit_code == 0:
        print(f"✓ 评测完成！耗时 {elapsed/60:.1f} 分钟")
        print()
        print("结果保存在 tests/evaluation/results/{时间戳}/ 目录")
        print("  - baseline_runs.csv : 每条查询的详细结果")
        print("  - table1_summary.json : Table 1 汇总数据")
        print("  - table1_summary.csv : Table 1 CSV 格式")
        print()
        print("对比之前的结果：tests/evaluation/results/20260817_101103/")
    else:
        print("✗ 运行失败，请检查错误信息")
    print("=" * 70)
    
    sys.exit(exit_code)
