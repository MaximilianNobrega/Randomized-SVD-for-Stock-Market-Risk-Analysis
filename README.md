# Randomized SVD for Stock Market Risk Analysis

**Python · NumPy · Numerical Linear Algebra · PCA · Random Matrix Theory**

A from-scratch implementation of the randomized SVD algorithm (Halko, Martinsson & Tropp, 2011), applied to 10 years of S&P 500 daily returns. It finds the main factors that drive the market, filters noise out of the correlation matrix with the Marchenko–Pastur law, and tests whether the cleaned matrix produces lower-risk portfolios on data it has not seen.

*APPM 3310 (Matrix Methods) final project, CU Boulder, Fall 2026. Co-authored with Anderson Pribble.*

---

## Key Results

| Result | Value |
|---|---|
| Speedup over exact SVD (460-stock matrix, k = 10) | **13× faster** (15.7 ms vs 203.6 ms) |
| Approximation error vs. best possible (k ≤ 10, q = 2) | **within ~0.1%** |
| Leading principal directions vs. exact SVD (cosine similarity) | **1.000, 0.99999, 0.9995** |
| Eigenvalues above the noise level | **18 of 460** |
| Out-of-sample risk reduction, cleaned vs. raw matrix | **28–35% lower variance** |
| Out-of-sample risk reduction, cleaned vs. equal weights | **11–19% lower variance** |

## Data

- Daily adjusted closing prices from Yahoo Finance, 2015–2025
- **Top-10 dataset:** NVDA, AAPL, MSFT, GOOGL, AMZN, META, AVGO, TSLA, BRK-B, JPM
- **S&P 500 dataset:** 2,638 trading days × 460 stocks (stocks missing ≥ 5% of days dropped)
- Prices converted to log returns, then standardized (mean 0, std 1) per stock

## What the Project Does

**1. PCA on the top 10 stocks** (`step1.py`, `step2.py`)
- Built the correlation matrix and its SVD; checked the SVD eigenvalues against the eigenvalues of the correlation matrix
- Factors found:
  - **PC1 – market factor:** all 10 stocks move together, 54% of variance
  - **PC2 – tech vs. financials:** JPM and BRK-B against the 8 tech stocks, 11% of variance
  - **PC3 – hardware vs. internet:** TSLA, NVDA, AVGO against META, GOOGL, AMZN, 8% of variance

**2. Randomized SVD from scratch** (`step3.py`)
- Random Gaussian test matrix → power iterations → QR factorization → SVD of a small projected matrix
- Compared accuracy across rank `k` and power iterations `q` using the Frobenius-norm error
- `q = 2` closes almost the entire gap to the exact SVD; `q = 0` is ~10% worse

**3. Noise filtering and portfolio risk** (`step4.py`)
- Used the Marchenko–Pastur law to find which eigenvalues stand out from random noise
- Replaced the noise eigenvalues with their average to "clean" the correlation matrix
- Built minimum-variance portfolios on early data and measured their risk on later, unseen data (50/60/70/80% train splits)
- Repeated the cleaning with the randomized SVD: within a few thousandths of the exact result while computing only the top 30 directions

## Figures

| | |
|---|---|
| ![Correlation heatmap](fig_corr_heatmap.png) | ![Variance explained](fig_variance_explained.png) |
| Correlations among the top 10 stocks | Variance explained by each principal component |
| ![PC loadings](fig_loadings.png) | ![PC1 vs market](fig_pc1_vs_market.png) |
| Stock weights in PC1–PC3 | PC1 tracks the average market return |
| ![rSVD error vs k](fig_rsvd_error_vs_k.png) | ![rSVD singular values](fig_rsvd_singular_values.png) |
| rSVD error vs. rank for q = 0, 1, 2 | Top 20 singular values, rSVD vs. exact |
| ![Noise check](Two%20Panel%20Noise%20Filter.png) | ![Adjusted noise zone](Marchenk%20Pastur%20Adjusted%20Noise%20Zone.png) |
| Random noise vs. real S&P 500 eigenvalues | Eigenvalues above the adjusted noise bound are real factors |

## Out-of-Sample Portfolio Variance (lower is better)

| Train split | Raw | Cleaned (exact) | Cleaned (adjusted) | Cleaned (rSVD) | Equal weight |
|---|---|---|---|---|---|
| 50% | 0.350 | 0.227 | 0.260 | 0.226 | 0.270 |
| 60% | 0.320 | 0.230 | 0.253 | 0.226 | 0.285 |
| 70% | 0.274 | **0.192** | 0.209 | 0.195 | 0.222 |
| 80% | 0.279 | 0.185 | 0.197 | 0.185 | 0.208 |

## How to Run

```bash
python3 -m pip install numpy pandas matplotlib yfinance requests lxml
python3 step1.py   # downloads prices, writes returns CSVs
python3 step2.py   # PCA on the top 10 stocks + figures
python3 step3.py   # randomized SVD accuracy and timing
python3 step4.py   # Marchenko–Pastur noise filter + portfolio tests
```

- Run `step1.py` first: the other scripts read the CSV files it creates
- Timings were measured on a MacBook Air and will vary by machine

## Files

| File | Purpose |
|---|---|
| `step1.py` | Download prices, clean data, compute log returns, standardize |
| `step2.py` | Correlation matrix, SVD/PCA, top-10 figures |
| `step3.py` | Randomized SVD, error vs. rank, speed comparison |
| `step4.py` | Noise filtering, minimum-variance portfolios, train/test splits |
| `APPM_3310_Project.tex` | Full written report |
| `results_info.txt` | Notes on results |

## Limitations

- All train/test splits come from the same 2015–2025 history, so they are not independent tests
- Uses today's S&P 500 members, so stocks that left the index are missing (survivorship bias)
- Portfolios allow short positions and ignore trading costs: this tests the risk model, not a trading strategy
- At 460 stocks the speedup is real but modest; the larger gains expected for bigger matrices were not tested

## Contributions

- **Maximilian Nobrega:** data download, PCA, randomized SVD implementation, SVD vs. rSVD accuracy and timing
- **Anderson Pribble:** data cleaning, noise reduction, portfolio risk analysis
- **Both:** written report

## References

- Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review, 53*(2), 217–288.
- Marchenko, V. A., & Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. *Mathematics of the USSR-Sbornik, 1*(4), 457–483.
- Markowitz, H. (1952). Portfolio selection. *The Journal of Finance, 7*(1), 77–91.

AI assistance was used in this project and is disclosed in the report.
