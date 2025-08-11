# Bitcoin Price Forecasting: Greykite, Prophet & ARIMA-GARCH

## Overview
This project evaluates the performance of **three forecasting frameworks**—**Greykite**, **Prophet**, and **ARIMA-GARCH**—for predicting the **log-close price of Bitcoin (BTC-USD)** from **September 2019 to March 2025**.  
The study aims to understand how these models handle **high volatility, non-stationarity, and sudden structural shifts** characteristic of cryptocurrency markets.

## Objectives
- Compare **classical statistical** and **modern machine learning** time series methods.
- Evaluate predictive accuracy using **MAPE** and **forecast precision**.
- Assess the ability of each framework to capture volatility and structural breaks.
- Explore feature engineering strategies for volatility-aware forecasting.

## Tech Stack
- **Languages:** Python  
- **Libraries:** Greykite (Silverkite), Prophet, pmdarima, arch, pandas, numpy, matplotlib, plotly  
- **Tools:** Jupyter Notebook, GitHub

## Dataset
- **Source:** [Yahoo Finance BTC-USD](https://finance.yahoo.com/quote/BTC-USD/)  
- **Range:** 2019-09-23 to 2025-03-07  
- **Frequency:** Daily  
- **Key Features:** Date, Open, High, Low, Close, Adjusted Close, Volume  
- **Transformations:**  
  - Log-transformation of close prices for variance stabilization  
  - Train-test split with last 30 days as the test set

## Project Structure

```
BITCOIN PRICE PREDICTION
│
├── Data
│ ├── BTC_updated.csv
│ ├── BTC2.csv
│ ├── BTCUSDNEW.csv
│ └── data_preprocessing.ipynb
├── EDA
│ └── EDA.ipynb
├── Exports
│ ├── Greykite-html.html
│ └── Prophet.html
├── Models
│ ├── btc_arima_garch.ipynb
│ ├── Greykite.ipynb
│ └── Prophet.ipynb
├── Plots
│ ├── intial_ACF.png
│ └── time_series_plot.png
├── Report
│ └── Final Report.pdf
├── .gitignore
└── README.md
```

## Methodology

### 1. **ARIMA-GARCH**
- Models **mean** (ARIMA) and **conditional variance** (GARCH) separately.
- Captures volatility clustering in Bitcoin returns.
- Achieved **best overall accuracy** (MAPE: 0.17%, Forecast Precision: 0.36).

### 2. **Prophet**
- Additive regression model with **trend, seasonality, and changepoints**.
- Variants tested:  
  - Baseline Prophet  
  - Prophet with Greykite changepoints  
  - Prophet with external regressors (volume, volatility)  
- Struggled with volatility modeling.

### 3. **Greykite (Silverkite)**
- Ridge regression-based framework with **explicit conditional variance modeling**.
- Multiple iterations tested:  
  - Baseline  
  - Fine-tuned with quadratic trend & custom changepoints  
  - Volatility-aware with 3-day & 7-day smoothing  
- Best Greykite configuration achieved **MAPE: 0.54%** with volatility-aware features.

## Results Summary

| Method                                     | Test MAPE | Forecast Precision |
|--------------------------------------------|-----------|--------------------|
| ARIMA(1,1,1)-GARCH(1,1)                    | **0.17%** | **0.36**           |
| ARIMA(1,1,1)                               | 0.49%     | 2.44               |
| Greykite - Best Volatility-Aware            | 0.54%     | 2.00               |
| Prophet - Best (External Regressors)       | 1.22%     | 9.04               |

## Key Insights
- **ARIMA-GARCH** excelled due to explicit volatility modeling.
- **Greykite** outperformed Prophet and provided better interpretability with changepoint detection.
- **Prophet** was easy to use but less effective for volatile assets due to lack of conditional variance modeling.
- Volatility-aware features significantly improved **Greykite** performance.

## Future Work
- Combine **Greykite** interpretability with **GARCH** volatility modeling.
- Explore **neural temporal encoders** for nonlinear dynamics.
- Test on **multi-asset crypto portfolios**.