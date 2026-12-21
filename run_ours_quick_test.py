"""
PyCharm 直接运行：快速测试 Ours (b3) 方法，20 条查询

等同于命令行：
python tests/evaluation/run_baseline_comparison.py --methods b3 --topk 10 --limit 20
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
    "--methods", "b3",          # 只跑 Ours (OptoMatKG)
    "--topk", "10",             # Top-10 召回
    "--limit", "20",            # 快速测试：只跑 20 条查询
]

# 导入并运行主函数
from tests.evaluation.run_baseline_comparison import main

if __name__ == "__main__":
    print("=" * 70)
    print("快速测试 Ours (OptoMatKG) - 20 条查询")
    print("=" * 70)
    print()
    
    exit_code = main()
    
    print()
    print("=" * 70)
    if exit_code == 0:
        print("✓ 测试完成！检查输出目录中的结果文件。")
        print()
        print("要运行完整 500 条评测，修改本文件第 18 行：")
        print('  "--limit", "20",  改为  # "--limit", "20",  (注释掉)')
    else:
        print("✗ 运行失败，请检查错误信息")
    print("=" * 70)
    
    sys.exit(exit_code)
