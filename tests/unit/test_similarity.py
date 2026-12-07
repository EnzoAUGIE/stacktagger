"""T09 similarity index over every question title (seam: ``build_index`` / ``SimilarityIndex``)."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pytest

from stacktagger.data.make_dataset import build_dataset
from stacktagger.search.similarity import SimilarityIndex, build_index
from tests.fixtures.fake_encoder import FakeEncoder


def _vocab(cfg) -> list[str]:
    """Every word of the mini dataset titles, so distinct titles get distinct vectors."""
    titles = pd.read_parquet(cfg.paths.dataset)["title"]
    return sorted({w for t in titles for w in t.lower().split()})


@pytest.fixture
def dataset(tmp_project) -> pd.DataFrame:
    build_dataset(tmp_project)
    return pd.read_parquet(tmp_project.paths.dataset)


@pytest.fixture
def encoder(tmp_project, dataset) -> FakeEncoder:
    return FakeEncoder(_vocab(tmp_project))


@pytest.fixture
def index(tmp_project, encoder) -> SimilarityIndex:
    return build_index(tmp_project, encoder)


def test_index_holds_every_question_including_out_of_space_ones(index, dataset):
    out_of_space = dataset[dataset["labels"].map(len) == 0]
    assert len(out_of_space) > 0
    assert index.n == len(dataset)
    hits = index.query(out_of_space["title"].iloc[0], k=1)
    assert hits[0].post_id == int(out_of_space["post_id"].iloc[0])


def test_build_reuses_a_matching_embeddings_cache_without_encoding(tmp_project, index):
    second = FakeEncoder(_vocab(tmp_project))
    rebuilt = build_index(tmp_project, second)
    assert second.calls == []
    assert rebuilt.n == index.n


def test_index_vectors_have_unit_norm(index):
    assert np.allclose(np.linalg.norm(index.embeddings, axis=1), 1.0, atol=1e-5)


def test_query_returns_k_results_sorted_by_decreasing_score(index):
    hits = index.query("How to marshal a struct in C#", k=4)
    assert len(hits) == 4
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    for hit in hits:
        assert isinstance(hit.post_id, int)
        assert hit.title
        assert hit.tags
        assert -1.0 <= hit.score <= 1.0 + 1e-6


def test_identical_title_comes_first_with_a_score_of_one(index, dataset):
    row = dataset.iloc[3]
    [hit] = index.query(row["title"], k=1)
    assert hit.post_id == int(row["post_id"])
    assert hit.title == row["title"]
    assert hit.tags == tuple(row["tags"])
    assert hit.score == pytest.approx(1.0, abs=1e-5)


def test_k_larger_than_the_index_returns_every_question(index):
    assert len(index.query("anything", k=index.n + 10)) == index.n


def test_save_then_load_answers_identically(tmp_path, index, encoder):
    index.save(tmp_path / "idx")
    reloaded = SimilarityIndex.load(tmp_path / "idx", encoder=encoder)
    assert reloaded.encoder_name == index.encoder_name
    assert reloaded.query("struct union c#", k=3) == index.query("struct union c#", k=3)


@pytest.mark.parametrize("field", ["n", "dim"])
def test_inconsistent_index_metadata_is_rejected(tmp_path, index, encoder, field):
    index.save(tmp_path / "idx")
    meta_path = tmp_path / "idx" / "index.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta[field] += 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        SimilarityIndex.load(tmp_path / "idx", encoder=encoder)


def test_query_takes_less_than_50_ms_on_the_mini_index(index):
    index.query("warm up", k=5)
    start = time.perf_counter()
    index.query("Pure virtual method called", k=5)
    assert (time.perf_counter() - start) * 1000 < 50
