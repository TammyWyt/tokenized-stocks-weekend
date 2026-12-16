# Tokenized Stocks: Liquidity, Efficiency and Price When the Exchange Is Closed

Code and processed data for the paper. The repository is anonymized for review.

## Contents

- `code/`: scripts that download the raw data (`fetch_*.py`) and scripts that compute the results
- `results/`: the numbers, tables and figures written by the scripts, and the processed panels (`*.csv.gz`)

The raw data are not included. They come from public endpoints that need no API key. Some exchanges only serve
recent bars (Gate and Hyperliquid), so a new download will not cover the early weekends for these venues. The
processed panels in `results/` cover the full sample.

## Note on the submitted version

The submitted PDF used incomplete five-minute bars for MEXC. The files here use the complete series. Numbers that
depend on MEXC therefore differ from the submitted PDF, as explained in the author response. Some files also contain
later tests that are not in the submitted PDF.

## Setup

Python 3.11.

```bash
cd code
pip install -r requirements.txt
```

Run every script from `code/`. The docstring at the top of each script lists its inputs and outputs.

## Download the raw data

| Data | Scripts |
| --- | --- |
| Stock, ETF and futures prices | `fetch_stock_prices.py` |
| Kraken trades | `fetch_kraken_trades.py` |
| Five-minute and hourly bars, perpetual funding | `fetch_fine.py`, `fetch_venues.py`, `fetch_hl_funding.py` |
| Issuer mints and redemptions | `fetch_ondo_logs.py`, `stocks_primary.py` |
| Token transfers on Ethereum | `sample_receipts.py`, `fetch_receipts.py`, `stocks_secondary.py` |
| DEX pools and swaps | `dex_pools_evm.py`, `fetch_dex_evm.py`, `dex_evm.py`, `fetch_mev.py`, `fetch_dex.py` |
| Solana | `fetch_solana.py`, `sample_solana.py`, `solana_primary.py` |
| Data for the additional checks | `fetch_rebuttal.py` |

## Compute the results

| Result | Script | Output in `results/` |
| --- | --- | --- |
| Price discovery, variance ratios, liquidity | `discovery_analysis.py` | `ds_numbers.tex`, `tab_is*.tex`, `tab_vr.tex`, `tab_liq.tex` |
| Weekend price as a forecast of Monday | `oracle_eval.py`, `oracle_eval.py fri20` | `orc_numbers.tex`, `orcb_numbers.tex`, `tab_oracle*.tex` |
| Capture from Friday 20:00 | `capture_fri20.py` | `capb_numbers.tex` |
| Pools, issuer band and arbitrage | `dex_analysis.py`, `access_analysis.py` | `dex_numbers.tex`, `acc_numbers.tex`, `tab_access.tex` |
| Tokenization and the underlying stock | `tokenization_did.py` | `td_numbers.tex`, `tab_did.tex` |
| Issuer and venue summaries | `stocks_analysis.py`, `stocks_extras.py`, `venue_analysis.py`, `solana_analysis.py`, `lifetime_cf.py` | `stk_numbers.tex`, `stk_extra.tex`, `tab_data.tex`, `venue_numbers.tex`, `sol_numbers.tex`, `lt_numbers.tex` |
| Crypto-linked stocks against the others | `panel_fixes.py` | `rev_numbers.tex`, `tab_split.tex` |
| Leadership tests and simulations | `is_montecarlo.py`, `perp_hourly.py`, `leadlag.py` (then with `ref`, `wk`, `refnull`), `power.py` | `mc_numbers.tex`, `ph_numbers.tex`, `ll_numbers.tex`, `pw_numbers.tex` |
| Figures | `figs_rev.py` | `fig_null.pdf`, `fig_capture.pdf` |
| Additional checks in the author response | `rebuttal_checks.py CHECK` | `rebuttal_checks.json`, `rebuttal_*_panel.csv.gz` |

`figs_rev.py` runs from the files in this repository. The other scripts need the raw data.
