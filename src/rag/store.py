"""Deterministic section- and page-aware ChromaDB RAG store."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import chromadb

from src.config.settings import get_settings

SECTION_HEADER_RE = re.compile(
    r"^##\s+(Section\s+[\d.]+:\s+.+?)\s+\(Page\s+(\d+)\)\s*$",
    re.MULTILINE,
)


class CitationRAGStore:
    """Persistent ChromaDB retriever preserving exact source, section, and page metadata."""

    DEFAULT_COLLECTION_NAME = "departmental_policies"

    def __init__(
        self,
        docs_dir: Optional[Union[str, Path]] = None,
        persist_dir: Optional[Union[str, Path]] = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        settings = get_settings()
        self.docs_dir = Path(docs_dir) if docs_dir else Path("data/docs")
        self.persist_dir = Path(persist_dir) if persist_dir else Path(settings.CHROMA_DB_DIR)
        self.collection_name = collection_name

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        if self.collection.count() == 0:
            self._ingest_documents()

    @staticmethod
    def parse_markdown_sections(file_path: Path) -> List[Dict[str, Any]]:
        """Parse a markdown file into deterministic section/page chunks."""
        content = file_path.read_text(encoding="utf-8")
        matches = list(SECTION_HEADER_RE.finditer(content))
        if not matches:
            return []

        chunks: List[Dict[str, Any]] = []
        source_name = file_path.name

        for idx, match in enumerate(matches):
            section_title = match.group(1).strip()
            page_num = int(match.group(2))

            body_start = match.end()
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
            body = content[body_start:body_end].strip()

            full_text = f"{section_title} (Page {page_num})\n{body}".strip()
            chunk_id = f"{source_name}::p{page_num}::{section_title}"

            chunks.append(
                {
                    "id": chunk_id,
                    "text": full_text,
                    "metadata": {
                        "source": source_name,
                        "section": section_title,
                        "page": page_num,
                    },
                }
            )

        return chunks

    def _ingest_documents(self) -> int:
        """Load and index all markdown policy files from ``self.docs_dir``."""
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Policy docs directory not found: {self.docs_dir}")

        md_files = sorted(self.docs_dir.glob("*.md"))
        all_chunks: List[Dict[str, Any]] = []
        for md_file in md_files:
            all_chunks.extend(self.parse_markdown_sections(md_file))

        if not all_chunks:
            return 0

        self.collection.upsert(
            ids=[c["id"] for c in all_chunks],
            documents=[c["text"] for c in all_chunks],
            metadatas=[c["metadata"] for c in all_chunks],
        )
        return len(all_chunks)

    def force_reindex(self) -> int:
        """Delete existing collection entries and re-ingest all policy documents."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return self._ingest_documents()

    def retrieve(
        self,
        query: str,
        source_filter: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k policy chunks, optionally filtered by source filename."""
        where_clause = {"source": source_filter} if source_filter else None

        if where_clause:
            matching = self.collection.get(where=where_clause, include=[])
            available = len(matching.get("ids", []))
        else:
            available = self.collection.count()

        if available == 0:
            return []

        n_results = min(top_k, available)
        raw = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            results.append(
                {
                    "source": meta["source"],
                    "section": meta["section"],
                    "page": int(meta["page"]),
                    "text": doc,
                    "distance": float(dist),
                }
            )
        return results

    def format_grounded_context(
        self,
        results_or_query: Union[str, List[Dict[str, Any]]],
        source_filter: Optional[str] = None,
        top_k: int = 3,
    ) -> str:
        """Format retrieved passages with ``[source | section | Page N]`` citation headers."""
        if isinstance(results_or_query, str):
            results = self.retrieve(
                query=results_or_query,
                source_filter=source_filter,
                top_k=top_k,
            )
        else:
            results = results_or_query

        if not results:
            return "No matching policy passages found."

        blocks: List[str] = []
        for item in results:
            header = f"[{item['source']} | {item['section']} | Page {item['page']}]"
            blocks.append(f"{header}\n{item['text']}")
        return "\n\n".join(blocks)
