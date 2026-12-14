# Machine Learning Volatility Predictor for GOLD

An experimental quantitative finance and machine-learning model for forecasting unusually large volatility moves in GOLD futures using historical market data, macroeconomic indicators, realized-volatility features, tail-quantile models, and walk-forward validation.

> **Important:** This is a research and educational project—not financial advice, a trading signal service, or a guarantee of profits. Model predictions can fail, market regimes change, and historical performance does not guarantee future results.

## What it does

- Downloads GOLD futures data with Yahoo Finance
- Builds four-hour GOLD bars from hourly data
- Aligns market timestamps to New York sessions and India Standard Time
- Adds VIX, DXY, and US 10-Year Treasury features
- Detects volatility jumps using bipower variation
- Calculates realized variance and realized quarticity
- Uses Garman–Klass and Rogers–Satchell volatility estimators
- Adds HAR and HARQ-style volatility features
- Includes CPI, NFP, and FOMC event flags
- Predicts the next bar’s relative volatility expansion
- Classifies whether the next bar reaches a 2× volatility target
- Combines mean, tail-quantile, econometric, and classification models
- Uses walk-forward testing with a purge gap
- Selects high-conviction alerts using rolling quantiles and cooldowns
- Generates a TradingView-style HTML chart with signal markers
- Displays analysis timestamps in UTC+5:30 / Asia-Kolkata time

## Model pipeline

```text
Yahoo Finance market data
          │
          ▼
  GOLD 1H → GOLD H4 bars
          │
          ├── Realized volatility
          ├── Jump and quarticity features
          ├── HAR/HARQ features
          ├── VIX, DXY, and US10Y data
          └── CPI, NFP, and FOMC calendar flags
          │
          ▼
 Walk-forward ML ensemble
          │
          ├── XGBoost mean regressor
          ├── XGBoost tail quantile regressor
          ├── Ridge HARQ baseline
          └── XGBoost 2× target classifier
          │
          ▼
 Quantile score + HTML chart + alert markers
```

## Main file

| File | Purpose |
| --- | --- |
| `Volatility Predictor ML with Tradingview.py` | Complete GOLD volatility forecasting pipeline and chart generator |

Only the predictor file is included in this repository. Datasets, trend-finder scripts, review sheets, and other experiments belong to separate projects.

## Key concepts

### Volatility target

The model labels a bar as a hit when the next bar’s range reaches at least `2.0×` its normal session-slot baseline.

### Feature engineering

- Log returns and normalized ranges
- Session-slot rolling medians
- HAR daily, weekly, and monthly volatility terms
- Volatility-of-volatility
- Realized variance and downside variance
- Bipower variation and jump share
- Realized quarticity and HARQ interaction
- Garman–Klass volatility
- Rogers–Satchell volatility
- VIX level and z-score
- DXY relative range
- US10Y change
- Scheduled macro-event indicators

### Model validation

The script uses chronological walk-forward windows and a purge gap between training and testing data. This helps reduce look-ahead leakage compared with a random train/test split, but it does not eliminate all modeling or data risks.

## Requirements

- Python 3.10+
- Internet access for Yahoo Finance data
- Google Colab or a local environment adapted to replace `google.colab.files`

Install the main dependencies:

```bash
pip install numpy pandas yfinance xgboost scikit-learn
```

The current script also imports:

```python
from google.colab import files
```

For local execution, replace the Colab download call with a local file export or save the generated HTML directly.

## Run in Google Colab

1. Open a new Google Colab notebook.
2. Upload `Volatility Predictor ML with Tradingview.py`.
3. Install the dependencies.
4. Run the script.
5. Review the printed validation metrics and generated HTML chart.

The script downloads approximately three years of daily macro data and up to 730 days of hourly GOLD futures data.

## Output

The script prints:

- Base rate of 2× volatility hits
- Walk-forward ranking AUC
- Number of isolated alerts
- Alert hit rate and average size multiple
- High-conviction and ultra-conviction statistics
- Month-by-month alert results
- Recent alerts in IST
- Top model feature drivers

It also generates:

```text
gold_har_ml_v6_ist.html
```

The chart uses Lightweight Charts and marks predicted high-volatility bars, hits, and misses.

## Configuration

The main settings are defined near the top of the script:

- `HIGH_MULT` — volatility expansion target
- `BASE_WINDOW` — session-slot baseline window
- `N_WINDOWS` — walk-forward test windows
- `PURGE` — train/test separation gap
- `COOLDOWN_BARS` — minimum distance between alerts
- `ROLL_WINDOW` — rolling threshold window
- `TOP_PCT_ALERT` — alert quantile threshold

Change these values only after documenting the experiment and evaluating the effect on unseen data.

## Limitations

- Yahoo Finance data can be delayed, revised, incomplete, or unavailable.
- Futures data may differ from a broker’s spot GOLD or XAUUSD feed.
- Macro event calendars require maintenance as dates change.
- A high AUC or hit rate is not proof of tradability.
- Transaction costs, spreads, slippage, liquidity, and execution are not modeled.
- The script does not place broker orders.
- The model does not provide guaranteed probabilities or returns.
- Changing thresholds after viewing results can create selection bias.

## Responsible use

Use this project for quantitative research, model evaluation, and educational experiments. Validate results with out-of-sample data, paper trading, and independent risk controls before considering any real-world use.

## SEO keywords

Machine learning volatility prediction, GOLD volatility forecasting, XAUUSD volatility model, quantitative finance Python, HARQ volatility, realized volatility, jump detection, XGBoost trading model, tail quantile regression, walk-forward validation, macroeconomic features, VIX DXY volatility, financial machine learning, quantitative trading research, GOLD futures analysis.

## License

Add a license before accepting contributions or redistributing the code.
