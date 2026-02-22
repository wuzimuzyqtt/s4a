# Quant Model

Layered quant project: data -> target -> factors -> model -> strategy -> backtest -> Streamlit app.

## Architecture

```mermaid
flowchart TB
  subgraph config [Config]
    C1[default.yaml]
    C2[symbols.yaml]
  end

  subgraph dataLayer [Data Layer]
    P1[prices.py]
    P2[news.py]
    P3[fundamentals.py]
    D1[(prices.parquet)]
    D2[(news.parquet)]
  end

  subgraph targetLayer [Target Layer]
    T1[definition.py]
    T2[compute.py]
    D3[(targets.parquet)]
  end

  subgraph factorLayer [Factor Layer]
    F1[momentum]
    F2[fundamentals]
    F3[news]
    F4[registry]
    D4[(factors.parquet)]
  end

  subgraph modelLayer [Model Layer]
    M1[train.py]
    M2[evaluate.py]
    A1[(model.joblib)]
  end

  subgraph strategyLayer [Strategy Layer]
    R1[rules.py]
    D5[(signals.parquet)]
  end

  subgraph backtestLayer [Backtest Layer]
    B1[engine.py]
    B2[metrics.py]
    D6[(backtest_results)]
  end

  subgraph appLayer [App Layer]
    A2[streamlit_app.py]
  end

  C1 --> P1
  C1 --> P2
  P1 --> D1
  P2 --> D2
  D1 --> T2
  T1 --> T2
  T2 --> D3
  D1 --> F1
  D2 --> F3
  D3 --> F4
  F1 --> F4
  F2 --> F4
  F3 --> F4
  F4 --> D4
  D3 --> M1
  D4 --> M1
  M1 --> A1
  A1 --> R1
  D4 --> R1
  R1 --> D5
  D5 --> B1
  D1 --> B1
  B1 --> B2
  B2 --> D6
  D6 --> A2
  A1 --> A2
  C1 --> A2
```

**Pipeline order:** Config → Data pull (prices, news) → Targets → Factors (registry) → Model train → Strategy (signals) → Backtest → App (read-only).

## Structure

- **config/** – default.yaml (symbols, target, factors, paths), symbols.yaml
- **data/** – pull (prices, fundamentals, news), schema, storage
- **targets/** – target definition and compute (forward return / binary)
- **factors/** – momentum, fundamentals, news; registry builds combined factor table
- **models/** – train, evaluate, artifacts (model + feature list)
- **strategy/** – rules (model -> signals), config
- **backtest/** – engine, metrics
- **app/** – Streamlit dashboard (strategy, predictions, backtest)
- **scripts/** – run_pipeline.py, run_backtest.py

## Setup

```bash
cd quant_model
pip install -r requirements.txt
```

Set env: `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY`, `FINNHUB_API_KEY` (or set in config).

## Run

1. **Pipeline** (fetch data, targets, factors, train):
   ```bash
   python scripts/run_pipeline.py
   ```
2. **Backtest** (signals from model, then backtest):
   ```bash
   python scripts/run_backtest.py
   ```
3. **App**:
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Config

Edit `config/default.yaml`: symbols, target (type, forward_days, threshold), factor switches, model and backtest params.
