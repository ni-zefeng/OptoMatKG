"""
快速测试本地 reranker 是否加载成功
"""

import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def test_reranker_load():
    print("=" * 60)
    print("测试本地 BGE-reranker-v2-m3 加载")
    print("=" * 60)
    
    # 1. 检查模型路径
    from kg.reranker import reranker_model_id, DEFAULT_RERANKER_LOCAL
    model_path = reranker_model_id()
    print(f"\n✓ 模型路径: {model_path}")
    print(f"  默认本地路径: {DEFAULT_RERANKER_LOCAL}")
    print(f"  config.json 存在: {(Path(model_path) / 'config.json').is_file()}")
    print(f"  model.safetensors 存在: {(Path(model_path) / 'model.safetensors').is_file()}")
    
    # 2. 加载模型
    print("\n正在加载 reranker...")
    try:
        from kg.reranker import _load_reranker
        reranker, backend = _load_reranker()
        print(f"✓ 加载成功！后端: {backend}")
    except Exception as e:
        print(f"✗ 加载失败: {e}")
        return False
    
    # 3. 测试打分
    print("\n测试查询-文档打分...")
    query = "High-efficiency GaAs photodetector with quantum well structure"
    docs = [
        "GaAs-based photodetector with InGaAs quantum wells showing high responsivity",
        "Silicon solar cell with efficiency of 20%",
        "Graphene transistor for high-speed electronics",
    ]
    
    try:
        from kg.reranker import rerank_evidence
        
        # 构造假的 evidence rows
        rows = []
        for i, doc in enumerate(docs):
            rows.append({
                "doi": f"10.1000/test{i}",
                "sys_id": f"sys{i}",
                "system_name": f"System {i}",
                "performances": doc,
            })
        
        reranked = rerank_evidence(query, rows, topk=3)
        
        print("\n打分结果（按相关性排序）：")
        for i, row in enumerate(reranked, 1):
            score = row.get("rerank_score", 0)
            print(f"  {i}. [分数={score:.4f}] {row['performances']}")
        
        print("\n✓ 测试通过！模型工作正常。")
        return True
        
    except Exception as e:
        print(f"✗ 打分失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_reranker_load()
    sys.exit(0 if success else 1)
