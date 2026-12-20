import json
from pathlib import Path

import pytest

from docintel.corpus import generate_corpus, load_golden, load_qa

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def small_corpus(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("corpus")
    generate_corpus(out, seed=20261220, per_type=1, manual_pages=12, include_manual=True)
    return out


@pytest.fixture(scope="session")
def golden_map(small_corpus):
    return {g.doc_id: g for g in load_golden(small_corpus)}


@pytest.fixture(scope="session")
def qa_items(small_corpus):
    return load_qa(small_corpus)


@pytest.fixture(scope="session")
def repo_results_dir() -> Path:
    return REPO_ROOT / "results"
