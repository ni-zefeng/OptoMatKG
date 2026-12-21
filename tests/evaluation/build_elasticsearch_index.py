#!/usr/bin/env python
"""
Bulk-index MatSciKG system profile cards (meta.jsonl) into Elasticsearch for BM25 baseline.

Prerequisites:
  - Elasticsearch 8.x running (e.g. docker run -d -p 9200:9200 elasticsearch:8.12.0)
  - pip install elasticsearch

Usage (project root):
  set ELASTICSEARCH_URL=http://localhost:9200
  python tests/evaluation/build_elasticsearch_index.py
  python tests/evaluation/build_elasticsearch_index.py --recreate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

from kg.matreason_embedding import default_index_dir

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INDEX_NAME = "matscikg_system_profiles"
BATCH = 2000


def main() -> int:
    parser = argparse.ArgumentParser(description="Index meta.jsonl into Elasticsearch")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--index-name", type=str, default=INDEX_NAME)
    parser.add_argument("--url", type=str, default=None, help="Elasticsearch URL")
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate index")
    args = parser.parse_args()

    import os

    url = args.url or os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    try:
        from elasticsearch import Elasticsearch, helpers
    except ImportError:
        logger.error("Install elasticsearch: pip install elasticsearch")
        return 1

    index_dir = args.index_dir or Path(default_index_dir())
    meta_path = index_dir / "meta.jsonl"
    if not meta_path.is_file():
        logger.error("meta.jsonl not found: %s", meta_path)
        return 1

    client = Elasticsearch(url)
    if not client.ping():
        logger.error("Cannot reach Elasticsearch at %s", url)
        return 1

    if args.recreate and client.indices.exists(index=args.index_name):
        client.indices.delete(index=args.index_name)
        logger.info("Deleted index %s", args.index_name)

    if not client.indices.exists(index=args.index_name):
        client.indices.create(
            index=args.index_name,
            mappings={
                "properties": {
                    "doi": {"type": "keyword"},
                    "sys_id": {"type": "keyword"},
                    "text": {"type": "text"},
                }
            },
        )
        logger.info("Created index %s", args.index_name)

    def actions():
        with open(meta_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                yield {
                    "_index": args.index_name,
                    "_id": str(row.get("sys_id") or i),
                    "doi": row.get("doi"),
                    "sys_id": row.get("sys_id"),
                    "text": row.get("text"),
                }

    count = 0
    for ok, info in helpers.streaming_bulk(client, actions(), chunk_size=BATCH):
        if not ok:
            logger.warning("Bulk error: %s", info)
        count += 1
        if count % 50000 == 0:
            logger.info("Indexed %d docs...", count)

    client.indices.refresh(index=args.index_name)
    logger.info("Done. Indexed documents from %s into %s", meta_path, args.index_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
