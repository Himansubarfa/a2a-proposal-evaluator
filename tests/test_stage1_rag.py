"""Stage 1 verification test for section- and page-aware RAG retrieval."""

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.store import CitationRAGStore


def run_stage1_rag_verification() -> None:
    """Re-index policy docs, query all 3 sources, assert metadata, and print citations."""
    store = CitationRAGStore()
    indexed_count = store.force_reindex()
    assert indexed_count == 9, f"Expected 9 indexed sections, got {indexed_count}"
    print(f"Re-indexed {indexed_count} policy sections into ChromaDB.\n")

    test_cases = [
        {
            "label": "Lab Resource Catalog — Cloud A100 GPU & API Caps",
            "query": "cloud A100 GPU cost and paid LLM API limits",
            "source_filter": "lab_resource_catalog.md",
            "expected_section": "Section 2.4: Cloud GPUs & Paid Third-Party APIs",
            "expected_page": 2,
        },
        {
            "label": "Department Guidelines — Team Size 5 Eligibility",
            "query": "team size 5 students minimum maximum eligibility",
            "source_filter": "department_guidelines.md",
            "expected_section": "Section 1.2: Team Composition & Eligibility",
            "expected_page": 1,
        },
        {
            "label": "Project Rubric — Quantitative Evaluation Metrics",
            "query": "quantitative evaluation metrics F1-score validation plan",
            "source_filter": "project_rubric.md",
            "expected_section": "Section 3.1: Evaluation Metrics & Validation Plan",
            "expected_page": 2,
        },
    ]

    for case in test_cases:
        results = store.retrieve(
            query=case["query"],
            source_filter=case["source_filter"],
            top_k=2,
        )
        assert results, f"Empty retrieval results for {case['source_filter']}"

        top = results[0]
        assert top["source"] == case["source_filter"], (
            f"Expected source {case['source_filter']}, got {top['source']}"
        )
        assert top["section"] == case["expected_section"], (
            f"Expected section {case['expected_section']!r}, got {top['section']!r}"
        )
        assert top["page"] == case["expected_page"], (
            f"Expected page {case['expected_page']}, got {top['page']}"
        )

        formatted = store.format_grounded_context(results)
        expected_header = (
            f"[{case['source_filter']} | {case['expected_section']} | Page {case['expected_page']}]"
        )
        assert expected_header in formatted, (
            f"Formatted context missing expected header: {expected_header}"
        )

        print(f"=== {case['label']} ===")
        print(formatted)
        print()

    print("Stage 1 RAG verification passed.")


def test_stage1_rag_retrieval() -> None:
    """Pytest entrypoint for Stage 1 RAG verification."""
    run_stage1_rag_verification()


if __name__ == "__main__":
    run_stage1_rag_verification()
