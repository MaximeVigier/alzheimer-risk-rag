"""
Tests unitaires — métrique déterministe de validité des citations (eval/compare_generators.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from compare_generators import citation_validity


def test_all_citations_in_context():
    assert citation_validity({"sources_cited": ["1", "2"], "retrieved_pmids": ["1", "2", "3"]}) == 1.0


def test_hallucinated_pmid_is_penalized():
    # "99" n'a jamais été fourni au modèle : citation inventée
    assert citation_validity({"sources_cited": ["1", "99"], "retrieved_pmids": ["1", "2"]}) == 0.5


def test_no_citation_returns_none():
    assert citation_validity({"sources_cited": [], "retrieved_pmids": ["1"]}) is None
