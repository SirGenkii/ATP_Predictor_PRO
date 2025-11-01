VENV?=.venv
PY?=$(VENV)/bin/python
PIP?=$(VENV)/bin/pip

.PHONY: venv install bronze dim-tournaments snapshots features train-nb offline prematch lint tests mlflow-up

venv:
	python3 -m venv $(VENV)

$(VENV)/.installed: requirements.txt pyproject.toml | venv
	$(PY) -m pip install --upgrade pip
	$(PIP) install -e .[dev]
	$(PIP) install -r requirements.txt
	touch $@

install: $(VENV)/.installed

kernel: install
	$(PY) -m ipykernel install --user --name=atp-predictor-pro

mlflow-up:
	docker compose -f docker/docker-compose.mlflow.yml up -d

bronze: install
	$(PY) scripts/generate_bronze_dataset.py
	@if [ "$${RUN_ODDS_ENRICH:-0}" = "1" ]; then \
		echo "→ Enrichissement odds activé (RUN_ODDS_ENRICH=1)"; \
		$(PY) scripts/enrich_bronze_with_oddsportal_odds.py || true; \
		$(PY) scripts/enrich_bronze_with_tennisdata_odds.py || true; \
	else \
		echo "→ Enrichissement odds ignoré (RUN_ODDS_ENRICH!=1)"; \
	fi
	@if [ "$${RUN_FLASHSCORE_SCRAPE:-0}" = "1" ]; then \
		echo "→ Scraping Flashscore activé (RUN_FLASHSCORE_SCRAPE=1)"; \
		$(PY) scripts/scrape_flashscore_matches.py --input "$${FLASHSCORE_INPUT}" --output "$${FLASHSCORE_OUTPUT}" || true; \
	else \
		echo "→ Scraping Flashscore ignoré (RUN_FLASHSCORE_SCRAPE!=1)"; \
	fi

dim-tournaments: install
	$(PY) -m src.dim.tournaments_build

snapshots: install
	$(PY) -m src.snapshots.player_surface_snapshots

features: install
	$(PY) -m src.features.matchup_features

train-nb: install
	$(PY) -m src.modeling.nb_baseline

offline: install
	$(PY) -m flows.offline_daily

prematch: install
	$(PY) -m flows.prematch_predict

lint: install
	ruff check src tests

tests: install
	pytest -q
