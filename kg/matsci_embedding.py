"""已迁移至 kg.matreason_embedding；本模块仅保留兼容导入。"""

from kg.matreason_embedding import (  # noqa: F401
    MatReasonEmbeddingService,
    MatSciBERTEmbeddingService,
    SemanticHit,
    calibrate_cosine_scores,
    card_text_has_performance,
    default_index_dir,
    get_matsci_service,
    get_matreason_service,
    index_available,
    save_index,
    semantic_search_for_merge,
    semantic_search_systems,
    system_card_text,
)

__all__ = [
    "MatReasonEmbeddingService",
    "MatSciBERTEmbeddingService",
    "SemanticHit",
    "default_index_dir",
    "get_matsci_service",
    "get_matreason_service",
    "index_available",
    "save_index",
    "semantic_search_systems",
    "semantic_search_for_merge",
    "card_text_has_performance",
    "calibrate_cosine_scores",
    "system_card_text",
]
