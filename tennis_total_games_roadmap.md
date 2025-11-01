# Tennis Total-Games — Roadmap & Tech Blueprint (Feast + MLflow + Prefect + Pandera)

**Goal:** rebuild a clean, professional pipeline to **predict the total number of games** per ATP match (pre‑match), with a robust **feature store** (Feast), **experimentation tracking** (MLflow), **orchestration** (Prefect), and **data contracts** (Pandera).  
This document consolidates our full design decisions and gives you copy‑paste code blocks, folder layout, and step‑by‑step flows you can implement directly in Cursor.

---

## 0) Scope & Principles

- **Target**: Pre‑match prediction of **total games** with two modeling paths:  
  **(A) Baseline distributional model** (mean μ + dispersion → NegBin/Normal → PMF/CDF) and  
  **(B) Tennis‑structural model**: estimate **p_hold_A/B** then **simulate** sets/match (Markov / Monte‑Carlo) to produce the full PMF of total games.
- **Anti‑leak/point‑in‑time**: every feature computed only with information **available ≤ match time** (`event_ts`), and using **as‑of joins** & **causal windows**.
- **Separation Offline vs Online**: one **dimensional table for tournaments (SCD2)** + **player snapshots** serve both **training (historical)** and **live** inference (pre‑match).
- **Reusability**: same snapshots power multiple models (winner, total, etc.) via **Feast**.
- **Traceability**: MLflow logs params/metrics/artifacts; Model Registry for promotion to Production.
- **Minimal friction**: start **offline‑only** Feast (DuckDB/Parquet). Add **online store (Redis)** later if needed.

---

## 1) Tech Stack

- **Compute**: Python 3.11+, **Polars**/**DuckDB** for fast joins/rollings/**asof**.
- **Feature Store**: **Feast** (offline first).
- **Orchestration**: **Prefect** (flows & tasks).
- **Data Contracts**: **Pandera** (schemas/ranges/not‑null/temporal sanity).
- **Experiment tracking**: **MLflow** Server (Docker), local client in code.
- **Storage**: Parquet (bronze/silver/gold); later MinIO/S3 if you want.

> Docker is only required for **MLflow server** at the beginning. Feast/Prefect/Pandera can run locally without Docker.

---

## 2) Repository Layout (proposed)

```
tennis-total-games/
├─ README.md
├─ .env.example
├─ .gitignore
├─ Makefile
├─ pyproject.toml
├─ configs/
│  ├─ settings.yaml                 # global switches (paths, windows, model params)
│  ├─ feast/feature_store.yaml      # Feast offline store (DuckDB)
│  ├─ overrides/tournament_overrides.csv  # indoor/rules exceptions (SCD2-like)
├─ data/
│  ├─ bronze/                       # raw/parsed (from TML + scrapers)
│  ├─ silver/                       # intermediate cleaned/normalized
│  ├─ gold/                         # point-in-time snapshots & dims
│  └─ feast/                        # Feast registry & DuckDB offline db
├─ feature_repo/                    # Feast repo (entities, feature views, on-demand)
│  ├─ entities.py
│  ├─ data_sources.py
│  ├─ feature_views.py
│  ├─ on_demand.py
│  └─ feature_service.py
├─ flows/                           # Prefect flows
│  ├─ offline_daily.py
│  └─ prematch_predict.py
├─ src/
│  ├─ bronze/
│  │  ├─ tml_repo.py                # your existing TML import logic (cleaned)
│  │  ├─ parse_scores.py            # produce total_games, set scores, etc.
│  │  └─ enrich_with_odds.py        # oddsportal/tennisdata enrichment (optional)
│  ├─ dim/
│  │  ├─ tournaments_build.py       # build SCD2 tournament dim from TML + overrides
│  │  └─ tournaments_schema.py      # Pandera schema for validation
│  ├─ snapshots/
│  │  ├─ player_surface_snapshots.py  # Hold/Break/SPW/Ace/DF/ELO/fatigue rolling (30/90/365)
│  │  └─ snapshots_schema.py
│  ├─ features/
│  │  ├─ matchup_features.py        # A vs B deltas/ratios + context flags
│  │  └─ features_schema.py
│  ├─ modeling/
│  │  ├─ nb_baseline.py             # μ+θ (NegBin/Normal) → PMF/CDF & calibration
│  │  ├─ hold_models.py             # estimate p_hold_A/B (logistic/ridge/GBM)
│  │  ├─ set_simulator.py           # Markov/Monte Carlo → PMF total games
│  │  ├─ metrics.py                 # RMSE/MAE/CRPS/NLL; calibration; reliability
│  │  └─ infer.py                   # load model from MLflow Registry, predict PMF
│  ├─ feast_io/
│  │  ├─ historical.py              # wrappers for feast.get_historical_features
│  │  └─ online.py                  # wrappers for feast.get_online_features
│  ├─ utils/
│  │  ├─ ids.py                     # canonical IDs, slugification, TML ↔ internal mapping
│  │  ├─ time.py                    # event_ts handling, rolling window helpers
│  │  └─ quality.py                 # Pandera helpers
│  └─ eval/
│     └─ backtests.py               # EV vs lines (if you integrate odds), CLV, bins
├─ tests/
│  ├─ test_anti_leak.py
│  ├─ test_snapshots_schema.py
│  └─ test_tournaments_dim.py
└─ scripts/                         # CLI entry points (dev convenience)
   ├─ generate_bronze_dataset.py          # from your current repo
   ├─ enrich_bronze_with_oddsportal_odds.py
   ├─ enrich_bronze_with_tennisdata_odds.py
   ├─ local_scrap_atp_ranking.py
   └─ scrape_flashscore_matches.py
```

### Mapping your existing files
- `scripts/generate_bronze_dataset.py` → keep as is; make it write to `data/bronze/`.
- `scripts/enrich_bronze_with_*_odds.py` → optional; keep to `data/bronze/odds_*.parquet`.
- `scripts/scrape_flashscore_matches.py` → remains under `scripts/` or move into `src/bronze/flashscore.py`.
- `src/tml_repo.py` → move to `src/bronze/tml_repo.py`.
- `src/enrichment/tournament_identity.py` → merge into `src/dim/tournaments_build.py` (resolver & overrides).
- `src/odds/*` & `src/scraping/flashscore/*` → move into `src/bronze/` namespace or keep separate if reused.

---

## 3) Data Contracts (Pandera) — essential schemas

### 3.1 Tournament Editions (SCD2)
```python
# src/dim/tournaments_schema.py
import pandera as pa
from pandera import Column, Check

TournamentEdition = pa.DataFrameSchema({
    "tournament_edition_id": Column(pa.String),        # e.g. "paris-bercy-2025"
    "name": Column(pa.String),
    "year": Column(pa.Int),
    "tourney_level": Column(pa.String, checks=Check.isin(["ATP250","ATP500","ATP1000","GS","CH"])),

    "surface": Column(pa.String, checks=Check.isin(["Hard","Clay","Grass","Carpet"])),
    "indoor_flag": Column(pa.Bool),
    "format": Column(pa.String, checks=Check.isin(["BO3","BO5"])),
    "final_set_tb_rule": Column(pa.String, checks=Check.isin(["tb7@6-6","tb10@6-6","advantage","tb7@12-12"])),

    "start_date": Column(pa.DateTime),
    "end_date": Column(pa.DateTime, nullable=True),
    "city": Column(pa.String, nullable=True),
    "country": Column(pa.String, nullable=True),
    "lat": Column(pa.Float, nullable=True),
    "lon": Column(pa.Float, nullable=True),
    "altitude_m": Column(pa.Float, nullable=True),

    "source_indoor": Column(pa.String, nullable=True),
    "source_rules": Column(pa.String, nullable=True),
    "confidence": Column(pa.String, checks=Check.isin(["low","medium","high","forecast"])),
}, strict=True)
```

### 3.2 Player Surface Snapshots
```python
# src/snapshots/snapshots_schema.py
import pandera as pa
from pandera import Column, Check

PlayerSnap = pa.DataFrameSchema({
    "player_id": Column(pa.String),
    "surface":   Column(pa.String, checks=Check.isin(["Hard","Clay","Grass","Carpet","All"])),
    "event_ts":  Column(pa.DateTime),  # as-of timestamp

    # rolling/ewm stats in [0,1]
    "hold_pct_30":   Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "break_pct_30":  Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "spw1_30":       Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "spw2_30":       Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "ace_rate_30":   Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "df_rate_30":    Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),

    "hold_pct_90":   Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "break_pct_90":  Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "spw1_90":       Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "spw2_90":       Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "ace_rate_90":   Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "df_rate_90":    Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),

    "hold_pct_365":  Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "break_pct_365": Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "spw1_365":      Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),
    "spw2_365":      Column(pa.Float, checks=[Check.ge(0), Check.le(1)]),

    "elo_surface": Column(pa.Float, nullable=True),
    "sets_7d":     Column(pa.Int, checks=Check.ge(0)),
    "rest_days":   Column(pa.Int, checks=Check.ge(0)),
}, strict=True)
```

### 3.3 Match Features (A vs B deltas)
```python
# src/features/features_schema.py
import pandera as pa
from pandera import Column, Check

MatchFeatures = pa.DataFrameSchema({
    "match_id": Column(pa.String),
    "event_ts": Column(pa.DateTime),
    "player_A_id": Column(pa.String),
    "player_B_id": Column(pa.String),
    "tournament_edition_id": Column(pa.String),
    "round_code": Column(pa.String),

    "delta_hold_90":  Column(pa.Float),   # e.g., A_hold_90 - B_hold_90
    "delta_break_90": Column(pa.Float),
    "delta_spw1_90":  Column(pa.Float),
    "delta_spw2_90":  Column(pa.Float),
    "delta_elo_surf": Column(pa.Float, nullable=True),
    "games_per_set_AB": Column(pa.Float, nullable=True),
    "tiebreak_rate_AB": Column(pa.Float, nullable=True),

    "surface_onehot_Hard": Column(pa.Int, checks=Check.isin([0,1])),
    "surface_onehot_Clay": Column(pa.Int, checks=Check.isin([0,1])),
    "surface_onehot_Grass": Column(pa.Int, checks=Check.isin([0,1])),
    "indoor_flag": Column(pa.Int, checks=Check.isin([0,1])),
    "format_BO5": Column(pa.Int, checks=Check.isin([0,1])),
}, strict=False)  # allow extension
```

---

## 4) Tournament Dimension (SCD2) — build & resolver

**Defaults**  
- Non‑Slams (ATP 250/500/1000): `format=BO3`, `final_set_tb_rule="tb7@6-6"` (ATP standard).
- Slams: since **2022**, `final_set_tb_rule="tb10@6-6"`; pre‑2022 use a small rule table per Slam; or start by simplifying to post‑2022 first.

**Exceptions mapping** (`configs/overrides/tournament_overrides.csv`)  
Short list covers most **indoor** events and specials:
```csv
tournament_slug,year_start,year_end,indoor_flag,format,final_set_tb_rule,note
rotterdam,2000,2099,true,BO3,tb7@6-6,ABN AMRO (Ahoy)
marseille,2000,2099,true,BO3,tb7@6-6,Open 13
vienna,2000,2099,true,BO3,tb7@6-6,Erste Bank Open
basel,2000,2099,true,BO3,tb7@6-6,Swiss Indoors
paris-bercy,2000,2099,true,BO3,tb7@6-6,ATP1000 Paris
atp-finals,2010,2099,true,BO3,tb7@6-6,Finals (London/Turin)
grand-slam,2022,2099,false,BO5,tb10@6-6,Unified TB final set
```
**Resolver (priority)**: _defaults(level/year) < overrides(slug±year) < manual override_.  
The same dimension is used **offline** (historical) and **online** (live context resolution).

---

## 5) Feast Design

### 5.1 `feature_store.yaml` (offline DuckDB)
```yaml
project: tennis
registry: data/feast/registry.db
provider: local
offline_store:
  type: duckdb
  config:
    database: data/feast/offline.duckdb
entity_key_serialization_version: 2
```

### 5.2 Entities
```python
# feature_repo/entities.py
from feast import Entity
player = Entity(name="player_id", join_keys=["player_id"])
tournament = Entity(name="tournament_edition_id", join_keys=["tournament_edition_id"])
```

### 5.3 Data Sources
```python
# feature_repo/data_sources.py
from feast import FileSource

player_surface_stats_90d_source = FileSource(
    path="data/gold/player_surface_stats_90d.parquet",
    timestamp_field="event_ts",
)
tournament_features_source = FileSource(
    path="data/gold/tournaments_editions.parquet",
    timestamp_field="start_date",  # or end_date; you just need a reasonable event_ts field
)
```

### 5.4 Feature Views
```python
# feature_repo/feature_views.py
from feast import FeatureView, Field
from feast.types import Float32, Int64, String, Bool
from .entities import player, tournament
from .data_sources import player_surface_stats_90d_source, tournament_features_source

player_surface_stats_90d = FeatureView(
    name="player_surface_stats_90d",
    entities=[player],
    ttl=None,
    schema=[
        Field(name="surface", dtype=String),
        Field(name="hold_pct_90", dtype=Float32),
        Field(name="break_pct_90", dtype=Float32),
        Field(name="spw1_90", dtype=Float32),
        Field(name="spw2_90", dtype=Float32),
        Field(name="ace_rate_90", dtype=Float32),
        Field(name="df_rate_90", dtype=Float32),
        Field(name="elo_surface", dtype=Float32),
        Field(name="sets_7d", dtype=Int64),
        Field(name="rest_days", dtype=Int64),
    ],
    source=player_surface_stats_90d_source,
)

tournament_features = FeatureView(
    name="tournament_features",
    entities=[tournament],
    ttl=None,
    schema=[
        Field(name="tourney_level", dtype=String),
        Field(name="surface", dtype=String),
        Field(name="indoor_flag", dtype=Bool),
        Field(name="format", dtype=String),
        Field(name="final_set_tb_rule", dtype=String),
    ],
    source=tournament_features_source,
)
```

### 5.5 On‑Demand Matchup Features
```python
# feature_repo/on_demand.py
from feast import on_demand_feature_view, RequestSource, Field
from feast.types import Float32, String
from .feature_views import player_surface_stats_90d, tournament_features

request = RequestSource(
    name="match_request",
    schema={
        "player_A_id": String,
        "player_B_id": String,
        "tournament_edition_id": String,
        "round_code": String,
    },
)

player_A = player_surface_stats_90d.with_name("A")
player_B = player_surface_stats_90d.with_name("B")
tourn = tournament_features

@on_demand_feature_view(
    sources=[player_A, player_B, tourn, request],
    schema=[
        Field(name="delta_hold_90", dtype=Float32),
        Field(name="delta_break_90", dtype=Float32),
        Field(name="delta_spw1_90", dtype=Float32),
        Field(name="delta_spw2_90", dtype=Float32),
    ],
)
def matchup_features(features):
    A, B = features["A"], features["B"]
    return {
        "delta_hold_90": float(A["hold_pct_90"] - B["hold_pct_90"]),
        "delta_break_90": float(A["break_pct_90"] - B["break_pct_90"]),
        "delta_spw1_90": float(A["spw1_90"] - B["spw1_90"]),
        "delta_spw2_90": float(A["spw2_90"] - B["spw2_90"]),
    }
```

### 5.6 Feature Service
```python
# feature_repo/feature_service.py
from feast import FeatureService
from .feature_views import player_surface_stats_90d, tournament_features
from .on_demand import matchup_features

tennis_total_prematch_v1 = FeatureService(
    name="tennis_total_prematch_v1",
    features=[player_surface_stats_90d, tournament_features, matchup_features],
)
```

### 5.7 Retrieval (historical & online)
```python
# src/feast_io/historical.py
from feast import FeatureStore

def build_training_df(store_path, matches_df, feature_refs):
    store = FeatureStore(repo_path=store_path)
    return store.get_historical_features(
        entity_df=matches_df.rename(columns={"event_ts":"event_timestamp"}),
        features=feature_refs,
    ).to_df()
```

```python
# src/feast_io/online.py
from feast import FeatureStore

def get_online_features(store_path, entity_row, feature_refs):
    store = FeatureStore(repo_path=store_path)
    return store.get_online_features(
        features=feature_refs,
        entity_rows=[entity_row],
    ).to_dict()
```

---

## 6) Offline → Online separation (clean)

**Offline** (daily/weekly):  
1) Build **bronze** from TML (and optional odds).  
2) Build **tournaments_editions** (from TML meta + `overrides.csv`) and validate (Pandera).  
3) Build **player snapshots** (30/90/365, per surface + All) with only data ≤ `event_ts` (as‑of joins). Validate.  
4) Materialize Feast (register sources and views), then `get_historical_features` to train.  
5) Train models, log to MLflow, possibly **promote** best model to **Production**.

**Online** (pre‑match request):  
- You pass **minimal** IDs & context: `{player_A_id, player_B_id, tournament_edition_id, event_ts, round_code}`.  
- System resolves tournament features (surface/format/rule) and fetches snapshots ≤ `event_ts` via Feast.  
- OnDemand view computes matchup deltas.  
- Model @Production outputs **PMF/CDF** of total games; you compute **P(Over/Under k.5)**; optionally EV if you have lines.

> **Rule of thumb**: no feature logic in the request. Only IDs + minimal context; features live in Feast definitions.

---

## 7) Modeling

### 7.1 Baseline (μ + dispersion → PMF/CDF)
- **X**: matchup deltas (Hold/Break/SPW1/2, ΔELO, fatigue, surface/indoor flags, BO5).  
- **Model**: GLM **Negative Binomial** (or regressor for μ + model σ/θ on residuals).  
- **Outputs**: \(\hat{\mu}\), \(\hat{\theta}\) → **PMF/CDF** of total games.  
- **Metrics**: RMSE/MAE on total, **CRPS**, **NLL**, reliability of O/U cuts (20.5–26.5), by surface & year.

### 7.2 Structural (p_hold → set simulator)
- Fit small models for **p_hold_A** and **p_hold_B** using snapshots: `Hold%`, `Break%_opp`, `SPW1/2`, `ΔELO_surface`, fatigue, indoor/outdoor & surface.  
- **Simulator** (Markov/Monte‑Carlo) with tie‑break rules & BO3/BO5 to produce **PMF** of total games.  
- Optimize model by maximizing **log‑likelihood** of observed totals (or minimizing **CRPS**).  
- Better shape (peaks at 20/22/24…) and calibration on alt lines.

---

## 8) Tournament enrichment strategy

- **Defaults by level** (ATP = BO3 TB@6‑6; Slams >=2022 TB10@6‑6).  
- **Overrides CSV** for indoor mainstays (Rotterdam, Vienna, Basel, Paris, …) + Finals/NextGen.  
- **SCD2**: keep (valid_from, valid_to) if a tournament changes venue/surface/rule; store `confidence` and `source_*`.  
- Optional: city/country/lat/lon → later join altitude or weather.  
- Use the **same dimension** offline & online.

---

## 9) Orchestration with Prefect

### 9.1 Offline Flow
```python
# flows/offline_daily.py
from prefect import flow, task
from src.dim.tournaments_build import build_tournaments_dim
from src.snapshots.player_surface_snapshots import build_snapshots
from src.feast_io.historical import build_training_df
from src.modeling.nb_baseline import train_nb_baseline

@task
def step_tournaments(): return build_tournaments_dim()

@task
def step_snapshots(): return build_snapshots()

@task
def step_train(): return train_nb_baseline()  # logs MLflow; returns run_id/model_uri

@flow
def offline_daily():
    step_tournaments()
    step_snapshots()
    step_train()

if __name__ == "__main__":
    offline_daily()
```

### 9.2 Pre‑match Flow
```python
# flows/prematch_predict.py
from prefect import flow, task
from src.feast_io.online import get_online_features
from src.modeling.infer import predict_total_pmf

@task
def resolve_request(req):  # check IDs, parse ts/round, set defaults
    return req

@task
def fetch_feats(ctx):
    entity_row = {
        "player_id": ctx["player_A_id"],
        "player_id__1": ctx["player_B_id"],
        "tournament_edition_id": ctx["tournament_edition_id"],
        "event_timestamp": ctx["event_ts"],
        "round_code": ctx["round_code"],
    }
    feats = get_online_features("feature_repo", entity_row, [
        "matchup_features:delta_hold_90",
        "matchup_features:delta_break_90",
        # add more features here...
    ])
    return feats

@task
def predict_and_emit(feats):
    pmf, cdf = predict_total_pmf(feats)  # load model @Production
    # compute P(over/under k.5), build DecisionRecord, return result
    return {"pmf": pmf, "cdf": cdf}

@flow
def prematch_predict(req):
    ctx = resolve_request(req)
    feats = fetch_feats(ctx)
    return predict_and_emit(feats)
```

---

## 10) MLflow usage (tracking + registry)

- Start MLflow server via Docker (as you already do).  
- **Log**: params (windows, features), metrics (RMSE, CRPS, NLL), artifacts (PMF plots, calibration curves), model object.  
- **Promote** best run to **Production** tag; `src/modeling/infer.py` loads the Production model for live inference.

**Example (inside `train_nb_baseline`)**
```python
import mlflow, mlflow.sklearn
with mlflow.start_run(run_name="nb_baseline"):
    # fit model...
    mlflow.log_params({"features":"delta_hold_90,delta_break_90,...","neg_bin":"yes"})
    mlflow.log_metrics({"rmse": rmse, "crps": crps, "nll": nll})
    mlflow.sklearn.log_model(model, artifact_path="model")
    # Optionally: register
    res = mlflow.register_model(f"runs:/{mlflow.active_run().info.run_id}/model", "tennis_total_nb")
```

---

## 11) Anti‑leak & tests

- **As‑of joins** only (≤ `event_ts`).  
- **Causal windows** (rolling/ewm) — never use future rows (`shift(-)`).  
- **Temporal splits** (train → val → test).  
- **Unit tests**:
```python
# tests/test_anti_leak.py
def test_asof_not_future():
    # assert that for every match event_ts, snapshot.event_ts <= event_ts
    ...
```
- **Pandera validate** each gold table (snapshots, tournaments) in the flow.

---

## 12) Makefile & Configs

**Makefile (extract)**
```makefile
PY=python

mlflow-up:
\tdocker compose -f docker/docker-compose.mlflow.yml up -d

bronze:
\t$(PY) scripts/generate_bronze_dataset.py

dim-tournaments:
\t$(PY) -m src.dim.tournaments_build

snapshots:
\t$(PY) -m src.snapshots.player_surface_snapshots

train-nb:
\t$(PY) -m src.modeling.nb_baseline

offline:
\t$(PY) -m flows.offline_daily

prematch:
\t$(PY) -m flows.prematch_predict
```

**configs/settings.yaml (example)**
```yaml
data:
  start: "2018-01-01"
  end: null
  surfaces: ["Hard","Clay","Grass"]
windows:
  rolling_days: [30, 90, 365]
model:
  nb_baseline:
    type: "neg_bin"    # or "normal_mu_sigma"
    params: {}
  hold_model:
    kind: "ridge"      # or "logistic"
calibration:
  method: "isotonic"   # for O/U cut probabilities
```

---

## 13) Future Enhancements

- **Online store** (Redis) for low‑latency `get_online_features`.  
- **Weather/altitude** join for outdoor tournaments.  
- **Odds integration**: scan alternate totals, compute **EV** & choose best line; **Kelly‑capped sizing**; track **CLV**.  
- **Quality dashboards**: calibration drift by surface, year; reliability diagrams in MLflow artifacts.  
- **Winner model reuse**: same snapshots in different FeatureService.

---

## 14) Minimal Checklist to Start

1) Create repo with folders above.  
2) Import your bronze scripts → write to `data/bronze/`.  
3) Implement **tournaments_build** with defaults + overrides CSV (indoor & rules).  
4) Implement **player_surface_snapshots** (30/90/365, as‑of). Validate with Pandera.  
5) Setup **Feast** offline (entities, sources, views, on‑demand).  
6) Build a first **training_df** via `get_historical_features`.  
7) Train **NB baseline**; log to MLflow; add calibration plots.  
8) Create **prefect flows** (`offline_daily`, `prematch_predict`).  
9) Add **tests** (anti‑leak & schemas).  
10) Iterate toward structural model (p_hold + simulator).

---

**You’re set.** Copy this file into your new Cursor project, scaffold the folders, and drop the code snippets where indicated. Ship the MVP (NB baseline) first, then move to the structural simulator for sharper PMFs on alt lines. Good luck 🟢
