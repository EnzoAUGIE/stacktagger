"""Tiny but real artefacts for the Render smoke test (T26): no torch, no network.

``uv run python -m tests.fixtures.build_smoke_models <directory>`` writes ``naive``,
``tfidf_linear`` (trained on the mini CSV), ``minilm_linear`` (logistic head on the fake ONNX
encoder) and ``similarity_index``. The directory is then mounted as ``/app/models``. The scores
mean nothing: only the loading and serving of each artefact are under test.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from stacktagger.config import Config, load_config
from stacktagger.data.load import load_raw
from stacktagger.data.preprocess import add_labels, binarize, select_top_labels, to_wide
from stacktagger.models.encoder_onnx import OnnxEncoder
from stacktagger.models.minilm_linear import MiniLMLinearModel
from stacktagger.models.registry import create_model
from stacktagger.search.similarity import SimilarityIndex
from tests.fixtures.fake_onnx_encoder import write_fake_onnx_encoder

MINI_CSV = Path(__file__).resolve().parent / "mini_posts.csv"
N_LABELS = 5


def build_smoke_models(directory: Path, cfg: Config) -> None:
    """Write the artefacts of the Render ``serving.yaml`` into ``directory``."""
    wide = to_wide(load_raw(MINI_CSV))
    labels, _ = select_top_labels(wide, N_LABELS)
    wide = add_labels(wide, labels)
    titles = wide["title"].tolist()
    Y = binarize(wide["labels"].tolist(), labels)

    for name in ("naive", "tfidf_linear"):
        model = create_model(name, cfg, labels)
        model.fit(titles, Y, titles, Y).save(directory / name)

    params = cfg.models["minilm_linear"]
    with tempfile.TemporaryDirectory() as tmp:
        source = write_fake_onnx_encoder(Path(tmp) / "encoder", onnx_file=cfg.encoder.onnx.file)
        encoder = OnnxEncoder.load(
            source,
            onnx_file=cfg.encoder.onnx.file,
            batch_size=params["batch_size"],
            normalize=params["normalize_embeddings"],
        )
        embeddings = encoder.encode(titles)
        minilm = MiniLMLinearModel(labels, params, cfg.seed, encoder=encoder)
        minilm.head = OneVsRestClassifier(LogisticRegression()).fit(embeddings, Y)
        minilm.thresholds = create_model("naive", cfg, labels).priors + 0.5
        minilm.save(directory / "minilm_linear")

    SimilarityIndex(
        embeddings,
        wide["post_id"].tolist(),
        titles,
        [tuple(tags) for tags in wide["tags"]],
        encoder=encoder,
        encoder_name=params["encoder"],
    ).save(directory / "similarity_index")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.stderr.write("usage: python -m tests.fixtures.build_smoke_models <directory>\n")
        return 2
    build_smoke_models(Path(argv[0]), load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
