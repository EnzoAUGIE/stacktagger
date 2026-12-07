"""T09 similarity index over every question title (seam: ``build_index`` / ``SimilarityIndex``)."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import pytest

from stacktagger.data.make_dataset import build_dataset
from stacktagger.models.encoder import SentenceEncoder
from stacktagger.search import similarity
from stacktagger.search.similarity import (
    SimilarityIndex,
    build_index,
    run_index,
    tag_overlap_at_k,
)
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
    expected = index.query("struct union c#", k=3)
    got = reloaded.query("struct union c#", k=3)
    # Float scores may differ by a few ulps across platforms (ARM vs x86 BLAS).
    assert [h.score for h in got] == pytest.approx([h.score for h in expected], abs=1e-6)
    assert {(h.post_id, h.title, h.tags) for h in got} == {
        (h.post_id, h.title, h.tags) for h in expected
    }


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


# --- tag-overlap@k -------------------------------------------------------------------------------


@pytest.fixture
def toy_index() -> SimilarityIndex:
    """Four questions on a plane: 1 and 2 point right, 3 and 4 point up."""
    embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    tags = [("a", "b"), ("b",), ("c",), ("a",)]
    return SimilarityIndex(
        embeddings,
        [1, 2, 3, 4],
        ["q1", "q2", "q3", "q4"],
        tags,
        encoder=FakeEncoder(),
        encoder_name="toy",
    )


def test_tag_overlap_on_a_hand_computed_toy_case(toy_index):
    # k=2 neighbours (itself excluded):
    #   q1 -> q2 (shares b), q4 (shares a)  : 2/2
    #   q2 -> q1 (shares b), q4 (a vs b)    : 1/2
    #   q3 -> q4 (a vs c),   q2 (b vs c)    : 0/2
    # mean = (1 + 0.5 + 0) / 3 = 0.5
    assert tag_overlap_at_k(toy_index, [1, 2, 3], k=2) == pytest.approx(0.5)


def test_a_question_is_never_its_own_neighbour(toy_index):
    rows = np.arange(toy_index.n)
    neighbours = toy_index.neighbours_of_rows(rows, k=toy_index.n)
    assert neighbours.shape == (4, 3)
    for row, found in zip(rows, neighbours, strict=True):
        assert row not in found


def test_tag_overlap_of_a_question_whose_only_neighbour_has_other_tags_is_zero(toy_index):
    assert tag_overlap_at_k(toy_index, [3], k=1) == 0.0


# --- run_index and main --------------------------------------------------------------------------


def test_run_index_writes_the_index_and_the_report_under_the_project(tmp_project, encoder):
    report = run_index(tmp_project, encoder)

    root = tmp_project.root
    assert tmp_project.paths.similarity_index.is_relative_to(root)
    for name in ("embeddings.npy", "metadata.parquet", "index.json"):
        assert (tmp_project.paths.similarity_index / name).exists()
    written = json.loads(tmp_project.paths.similarity_report.read_text(encoding="utf-8"))
    assert written == report
    assert tmp_project.paths.similarity_report.is_relative_to(root)

    n_test = len(json.loads(tmp_project.paths.splits.read_text(encoding="utf-8"))["test"])
    assert report["split"] == "test"
    assert report["n_queries"] == n_test
    assert report["k"] == tmp_project.search.k
    assert report["n_indexed"] == len(pd.read_parquet(tmp_project.paths.dataset))
    assert report["encoder"] == tmp_project.models["minilm_linear"]["encoder"]
    assert 0.0 <= report["tag_overlap_at_k"] <= 1.0
    assert set(report["query_latency_ms"]) == {"p50", "p95"}
    assert report["query_latency_ms"]["p50"] <= report["query_latency_ms"]["p95"]


def test_main_builds_the_index_of_the_configured_project(tmp_project, encoder, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(tmp_project.root / "configs" / "config.yaml"))
    monkeypatch.setattr(similarity, "default_encoder", lambda cfg: encoder)

    assert similarity.main() == 0
    assert tmp_project.paths.similarity_report.exists()
    assert SimilarityIndex.load(tmp_project.paths.similarity_index, encoder).n > 0


def test_default_encoder_reads_the_saved_minilm_encoder_offline(tmp_project):
    encoder_dir = tmp_project.paths.models_dir / "minilm_linear" / "encoder"
    encoder_dir.mkdir(parents=True)
    encoder = similarity.default_encoder(tmp_project)
    assert isinstance(encoder, SentenceEncoder)
    assert encoder.source == encoder_dir
    assert encoder.local_files_only is True


def test_default_encoder_without_saved_encoder_warns_and_uses_the_hub_id(tmp_project, caplog):
    with caplog.at_level(logging.WARNING, logger="stacktagger.search.similarity"):
        encoder = similarity.default_encoder(tmp_project)
    assert encoder.source == tmp_project.models["minilm_linear"]["encoder"]
    assert encoder.local_files_only is False
    assert any(r.levelno == logging.WARNING for r in caplog.records)
