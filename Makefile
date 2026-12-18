.DEFAULT_GOAL := help
.PHONY: help setup setup-extra data train-baseline train-bert train-bert-resume index evaluate report val-summary experiments-summary error-analysis all mlflow serve app \
	test test-slow cov lint format docker docker-down docker-logs export-onnx onnx-parity measure-render \
	drift drift-report drift-guard drift-notebook data-v2 train-baseline-v2 train-bert-v2 train-bert-v2-resume val-summary-v2 index-v2 evaluate-v2 report-v2 publish-v2 export-onnx-v2 onnx-parity-v2 threshold-curve-v2

help: ## Liste les cibles disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## Installe les dépendances (dl, app, dev, serve) et vérifie l'architecture
	uv sync --extra dl --extra app --extra dev --extra serve
	@uv run python -c "import platform, torch; a = platform.machine(); print('architecture:', a, '| mps:', torch.backends.mps.is_available()); print('ATTENTION: architecture non arm64 (Rosetta ?)' if a != 'arm64' else '')"

setup-extra: ## Installe aussi l'extra « extra » (BERTopic, ONNX)
	uv sync --extra dl --extra app --extra dev --extra serve --extra extra

data: ## Construit data/processed/ (dataset, labels, splits)
	uv run python -m stacktagger.data.make_dataset

train-baseline: ## Entraîne naive, tfidf_linear, minilm_linear
	uv run python -m stacktagger.train --model naive --model tfidf_linear --model minilm_linear

train-bert: ## Entraîne DistilBERT
	uv run python -m stacktagger.train --model distilbert

train-bert-resume: ## Reprend DistilBERT depuis models/distilbert/checkpoints/ (T21)
	uv run python -m stacktagger.train --model distilbert --resume

index: ## Construit l'index de similarité et reports/similarity.json (T09)
	uv run python -m stacktagger.search.similarity

evaluate: ## Évalue les modèles entraînés vers reports/metrics/ (+ val_metrics.json, comparison.md)
	uv run python -m stacktagger.evaluate
	uv run python -m stacktagger.export_val
	uv run python -m stacktagger.report

report: ## Régénère reports/comparison.md et ses figures depuis les JSON (T15)
	uv run python -m stacktagger.report

val-summary: ## Recopie les métriques val de models/*/train_meta.json vers reports/val_metrics.json
	uv run python -m stacktagger.export_val

experiments-summary: ## Exporte les expériences DistilBERT de l'issue #8 (gh) vers reports/ (T15)
	uv run python -m stacktagger.export_experiments

error-analysis: ## Exécute le notebook 02 d'analyse d'erreurs (T16, extra dl, lecture seule)
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_error_analysis.ipynb

all: data train-baseline train-bert index evaluate ## Pipeline complet

drift: ## Mesure la dérive des modèles v1 sur le jeu récent (OUVERTURE UNIQUE) puis rend les rapports (T27)
	uv run python -m stacktagger.drift && uv run python -m stacktagger.drift_report

drift-report: ## Régénère reports/drift_recent.md et le bloc de docs/EDA_FINDINGS.md depuis le JSON (T27)
	uv run python -m stacktagger.drift_report

drift-guard: ## Garde-fou de dérive du modèle servi : lit les JSON, ne réévalue rien ; code 1 si la baisse dépasse X (T29)
	uv run python -m stacktagger.drift_guard

drift-notebook: ## Exécute notebooks/03_drift.ipynb (lit reports/drift_recent.json seulement, ne réévalue rien) (T28)
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_drift.ipynb

data-v2: ## Construit data/processed/v2/ (dataset, labels, split avec négatifs) et reports/v2/split_v2.json (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.data.make_dataset_v2

train-baseline-v2: ## Entraîne naive, tfidf_linear, minilm_linear en v2 vers models/v2/ (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.train --model naive --model tfidf_linear --model minilm_linear

train-bert-v2: ## Entraîne DistilBERT v2 (3 seeds, checkpoints models/v2/distilbert/checkpoints, long : caffeinate -i) (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.train --model distilbert

train-bert-v2-resume: ## Reprend DistilBERT v2 depuis ses checkpoints (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.train --model distilbert --resume

val-summary-v2: ## Recopie les métriques de Val v2 de models/v2/*/train_meta.json vers reports/v2/val_metrics.json (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.export_val

index-v2: ## COPIE l'index de similarité v1 vers models/v2/ (même encodeur ; ne jamais lancer make index en v2) (T28)
	mkdir -p models/v2/similarity_index
	cp -R models/similarity_index/. models/v2/similarity_index/

evaluate-v2: ## OUVERTURE UNIQUE du test récent v2 : 12 JSON dans reports/v2/metrics/ (T28, à la toute fin)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.evaluate_v2

report-v2: ## Génère reports/v2/comparison.md et ses figures depuis les JSON de reports/v2/ (T28, après evaluate-v2)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.report_v2

publish-v2: ## ESSAI À BLANC de la publication Hub dans v2/ (liste les fichiers ; --push est réservé à Enzo) (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python scripts/publish_models_hf.py

export-onnx-v2: ## Exporte l'encodeur de models/v2/minilm_linear en ONNX fp32 (PRÉPARÉ, non exécuté ; extras dl et serve) (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python scripts/export_onnx.py --no-quantize

onnx-parity-v2: ## Parité ONNX / torch sur Val v2 vers reports/v2/onnx_parity.json (PRÉPARÉ, non exécuté) (T28)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.onnx_parity

mlflow: ## Interface MLflow sur :5000
	uv run mlflow ui --backend-store-uri "$$(uv run python -m stacktagger.tracking)" --port 5000

serve: ## API FastAPI sur :8000 (T10, configs/serving.yaml)
	uv run python -m stacktagger.api.main

app: ## Démo Streamlit sur :8501 (T11, API_URL et REPORTS_DIR)
	uv run streamlit run app/streamlit_app.py --server.port 8501

test: ## Tests rapides
	uv run pytest -q

test-slow: ## Tests de non-régression (lents)
	uv run pytest -q -m slow

cov: ## Tests avec couverture
	uv run pytest --cov=stacktagger --cov-report=term-missing

lint: ## Ruff check + format --check
	uv run ruff check . && uv run ruff format --check .

format: ## Formate et corrige avec ruff
	uv run ruff format . && uv run ruff check --fix .

docker: ## API (:8000) + démo (:8501) en conteneurs (T12, docs/deployment.md)
	docker compose up --build

docker-down: ## Arrête et supprime les conteneurs (T12)
	docker compose down

docker-logs: ## Suit les logs des conteneurs (T12)
	docker compose logs -f

export-onnx: ## Exporte l'encodeur MiniLM en ONNX (fp32 + int8 candidat, T26, extras dl et serve)
	uv run python scripts/export_onnx.py

onnx-parity: ## Parité ONNX / torch sur Val vers reports/onnx_parity.json (T26)
	uv run python -m stacktagger.onnx_parity

measure-render: ## Mesure les images Render (512 Mo, 0,1 CPU) vers reports/render_local.json (T26)
	docker build -f deploy/render/api.Dockerfile -t stacktagger-render-api:local .
	docker build -f deploy/render/ui.Dockerfile -t stacktagger-render-ui:local .
	uv run python scripts/measure_render.py

threshold-curve-v2: ## Courbe micro-F1 / faux positifs hors vocabulaire vs seuil global, sur Val v2 UNIQUEMENT, vers reports/v2/ (#42)
	STACKTAGGER_CONFIG=configs/config_v2.yaml uv run python -m stacktagger.threshold_curve
