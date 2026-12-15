"""Rebuild the persisted cosine ChromaDB help-center index in chroma_store/.

Run from repository root:
    PYTHONPATH=. python scripts/partD_build_index.py
"""

from __future__ import annotations

import json

from app.assistant import build_chroma_index


def main() -> None:
    stats = build_chroma_index()
    print(
        f"Chroma index built | collection={stats['collection_name']} | count={stats['count']} | "
        f"dim={stats['embedding_dim']} | max_norm_err={stats['max_norm_err']:.2e} | "
        f"max_len_text={stats['max_raw_len']} | max_len_indexed={stats['max_indexed_len']} | "
        f"chunks={stats['indexed_chunk_count']}"
    )
    print(f"Metadata-filtered query ({stats['filtered_where']}): {stats['filtered_query']}")
    for row in stats["filtered_results"]:
        print(
            f"  - {row['doc_id']} (cat={row['category']}, sim={row['similarity']:.4f}): {row['document']}"
        )


if __name__ == "__main__":
    main()
