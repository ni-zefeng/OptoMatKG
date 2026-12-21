"""
PyCharm 直接运行：对比 BM25 vs Ours，20 条查询

等同于命令行：
python tests/evaluation/run_baseline_comparison.py --methods bm25,b3 --topk 10 --limit 20
"""

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 里
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 模拟命令行参数
sys.argv = [
    "run_baseline_comparison.py",
    "--methods", "bm25,b3",     # BM25 基线 + Ours
    "--topk", "10",             # Top-10 召回
    "--limit", "20",            # 快速测试：20 条
]

# 导入并运行主函数
from tests.evaluation.run_baseline_comparison import main

if __name__ == "__main__":
    print("=" * 70)
    print("对比 BM25 vs Ours (OptoMatKG) - 20 条查询")
    print("=" * 70)
    print()
    
    exit_code = main()
    
    print()
    print("=" * 70)
    if exit_code == 0:
        print("✓ 对比完成！")
        print()
        print("查看输出中的 R@10 和 MRR：")
        print("  - 如果两者完全相同 → reranker 未生效，检查日志")
        print("  - 如果 Ours 略高于 BM25 → reranker 正常工作")
        print()
        print("要运行完整 500 条，修改本文件第 18 行：")
        print('  "--limit", "20",  改为  # "--limit", "20",')
    else:
        print("✗ 运行失败，请检查错误信息")
    print("=" * 70)
    
    sys.exit(exit_code)
