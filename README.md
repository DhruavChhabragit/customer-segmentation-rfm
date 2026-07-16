# Board & Brew — Customer Segmentation & Lifetime Value Analysis

RFM segmentation and Customer Lifetime Value (CLV) modeling on 5+ years of coffee-shop transaction data, with statistical testing to identify which customer behaviors actually drive revenue.

> **Note on the data:** This project recreates the methodology and findings of an MBA customer analytics case study I completed (RFM segmentation, CLV modeling, ANOVA testing on N=1,621 identified customers, 2020–2025). The original dataset was proprietary course material, so this repo uses a synthetic dataset generated to match its structure and behavioral patterns — same customer count, same ~25% anonymous-transaction rate, and the same core insight (frequency, not recency, is the dominant driver of customer value). See `data/generate_synthetic_data.py` for exactly how it's built. All numbers below come from running this pipeline end to end on that synthetic data.

## Business Problem

Board & Brew wanted to know: **which customers are actually worth investing retention and loyalty budget in, and why?** Rather than treating all repeat customers the same, this analysis breaks revenue down by *recency* (how recently they visited), *frequency* (how often), and *monetary value* (how much they spend) — then tests statistically whether these segments are truly different, or just noise.

## Methodology

1. **Data aggregation** — roll up transaction-level data to one row per customer (Recency, Frequency, Monetary)
2. **RFM segmentation** — split customers into terciles on Recency (Recent / Moderate / Lapsed) and Frequency (Low / Medium / High)
3. **CLV modeling** — `CLV = Avg Purchase Value × Purchase Frequency × Customer Lifespan × Profit Margin (25%)`
4. **Statistical testing** — one-way ANOVA + Bonferroni-corrected pairwise t-tests to confirm segment differences are statistically significant, not incidental
5. **Visualization** — revenue-by-segment charts and a recency/monetary scatter colored by frequency tier

## Key Findings

- **Frequency is the dominant driver of customer value.** The ANOVA F-statistic for revenue by Frequency segment (F = 1294.8) dwarfs the F-statistic for Recency (F = 283.9) — frequency explains far more of the variance in customer revenue than recency does.
- **High-frequency customers are worth dramatically more.** High-frequency customers generate roughly **26x more revenue** on average than low-frequency customers in this dataset ($494.88 vs. $18.79 average revenue).
- **Every recency tier is statistically distinct.** Recent customers out-spend Moderate customers by $228.77 on average, and Lapsed customers by $322.72 — all differences significant at p < .001 after Bonferroni correction.
- **~25% of transactions are anonymous** (no loyalty account tied to the sale) — a real blind spot for any CRM or retention strategy built purely on identified-customer data.

| Segment (Frequency) | Customers | Avg. Revenue | Median Revenue |
|---|---|---|---|
| Low | 540 | $18.79 | $16.74 |
| Medium | 540 | $89.96 | $80.66 |
| High | 540 | $494.88 | $366.70 |

## Managerial Implications

- **Prioritize frequency-driving loyalty mechanics** (punch cards, subscription tiers, habit-forming promotions) over one-off discount campaigns — frequency is the lever with the largest effect on lifetime value.
- **Build a win-back trigger for the Moderate → Lapsed transition**, since the revenue drop-off between these tiers is large and statistically significant — catching customers before they fully lapse protects meaningfully more revenue than trying to reactivate long-lapsed customers.
- **Invest in identifying the anonymous 25%** (loyalty sign-up incentives at checkout) — a quarter of transactions are currently invisible to any segmentation or retention strategy.

## Repo Structure

```
board-and-brew-customer-analytics/
├── data/
│   ├── generate_synthetic_data.py   # builds the synthetic transaction dataset
│   ├── transactions.csv              # identified customer transactions
│   ├── customers.csv                 # customer signup/churn metadata
│   ├── anonymous_transactions.csv    # unidentified walk-in transactions
│   └── rfm_output.csv                # final RFM + CLV table (generated)
├── analysis/
│   ├── rfm_clv_analysis.py           # full analysis pipeline
│   └── results_summary.txt           # ANOVA + post-hoc output (generated)
├── images/                            # charts (generated)
└── README.md
```

## Tech Stack

Python · pandas · NumPy · SciPy (ANOVA, t-tests) · seaborn/matplotlib

## Running This Project

```bash
pip install pandas numpy scipy matplotlib seaborn
python data/generate_synthetic_data.py
python analysis/rfm_clv_analysis.py
```
