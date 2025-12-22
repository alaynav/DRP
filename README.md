# EWMA Bollinger Trading Strategy

This project implements a statistically driven **mean-reversion trading strategy** using
Exponentially Weighted Moving Average (EWMA) Bollinger Bands on minute-level equity data.
The system includes historical backtesting, parameter selection via Sharpe ratio,
walk-forward (out-of-sample) evaluation, and an optional Alpaca paper/live trading loop.

## Strategy Overview
- Estimate short-term fair value using an **EWMA** of price
- Estimate volatility using **exponentially weighted standard deviation**
- Compute a **z-score** of price relative to fair value
- Enter **mean-reversion positions** when |z| exceeds a threshold
- Position size scales with signal strength and is capped for risk control

## Features
- Minute-level market data via Alpaca
- EWMA Bollinger Band signal construction
- Grid search over lookback windows and entry thresholds
- **Date-based walk-forward validation** (train / test split)
- Transaction cost model and turnover measurement
- Risk controls: position caps, drawdown stop, flatten before close
- Optional paper or live trading loop

## Metrics Reported
- Sharpe ratio (annualized)
- Maximum drawdown
- Turnover
- Total return

## Requirements
- Python 3.9+
- `pandas`, `numpy`
- `alpaca_trade_api`

## Setup
Set Alpaca credentials as environment variables:

```bash
export alpaca_api_key="YOUR_KEY"
export alpaca_api_secret="YOUR_SECRET"
export alpaca_base_url="https://paper-api.alpaca.markets"
