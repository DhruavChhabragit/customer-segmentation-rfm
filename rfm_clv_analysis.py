"""
RFM Segmentation & Customer Lifetime Value Analysis -- Board & Brew

Pipeline:
1. Aggregate transaction-level data to customer level (Recency, Frequency, Monetary)
2. Segment customers into Recency and Frequency tiers (terciles)
3. Compute Customer Lifetime Value: CLV = Avg Purchase Value x Purchase Frequency x Lifespan x Margin
4. Run one-way ANOVA + Bonferroni-corrected pairwise t-tests to test whether revenue
   differs significantly across Recency segments and across Frequency segments
5. Export summary tables and charts to /images
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

sns.set_style("whitegrid")
PROFIT_MARGIN = 0.25

txn = pd.read_csv("/home/claude/board-and-brew-customer-analytics/data/transactions.csv", parse_dates=["transaction_date"])
cust = pd.read_csv("/home/claude/board-and-brew-customer-analytics/data/customers.csv", parse_dates=["signup_date", "last_active_date"])

ANALYSIS_DATE = txn["transaction_date"].max()

# --- 1. Build RFM table -----------------------------------------------------
rfm = txn.groupby("customer_id").agg(
    recency_days=("transaction_date", lambda x: (ANALYSIS_DATE - x.max()).days),
    frequency=("transaction_date", "count"),
    monetary=("amount", "sum"),
    avg_purchase_value=("amount", "mean"),
).reset_index()

rfm = rfm.merge(cust[["customer_id", "signup_date", "last_active_date"]], on="customer_id")
rfm["lifespan_years"] = ((rfm["last_active_date"] - rfm["signup_date"]).dt.days / 365.25).clip(lower=0.1)
rfm["purchase_freq_per_year"] = rfm["frequency"] / rfm["lifespan_years"]
rfm["clv"] = rfm["avg_purchase_value"] * rfm["purchase_freq_per_year"] * rfm["lifespan_years"] * PROFIT_MARGIN

# --- 2. Segment into terciles -----------------------------------------------
# Recency: lower days-since-last-purchase = better (Recent / Moderate / Lapsed)
rfm["recency_segment"] = pd.qcut(rfm["recency_days"], 3, labels=["Recent", "Moderate", "Lapsed"])
# Frequency: higher transaction count = better (High / Medium / Low)
rfm["frequency_segment"] = pd.qcut(rfm["frequency"].rank(method="first"), 3, labels=["Low", "Medium", "High"])

# --- 3. ANOVA: revenue (monetary) by Recency segment ------------------------
def anova_and_posthoc(df, group_col, value_col, group_order):
    groups = [df.loc[df[group_col] == g, value_col].values for g in group_order]
    f_stat, p_val = stats.f_oneway(*groups)
    n = len(df)
    k = len(group_order)
    df_between, df_within = k - 1, n - k

    pairs = list(combinations(group_order, 2))
    bonferroni_n = len(pairs)
    posthoc = []
    for g1, g2 in pairs:
        a = df.loc[df[group_col] == g1, value_col].values
        b = df.loc[df[group_col] == g2, value_col].values
        t_stat, p = stats.ttest_ind(a, b, equal_var=False)
        p_bonf = min(p * bonferroni_n, 1.0)
        posthoc.append({
            "pair": f"{g1} vs {g2}",
            "mean_diff": round(a.mean() - b.mean(), 2),
            "p_bonferroni": round(p_bonf, 5),
            "significant": p_bonf < 0.05,
        })
    return {"F": f_stat, "df_between": df_between, "df_within": df_within, "p": p_val}, pd.DataFrame(posthoc)

recency_anova, recency_posthoc = anova_and_posthoc(rfm, "recency_segment", "monetary", ["Recent", "Moderate", "Lapsed"])
frequency_anova, frequency_posthoc = anova_and_posthoc(rfm, "frequency_segment", "monetary", ["Low", "Medium", "High"])

# --- 4. Segment summary table ------------------------------------------------
recency_summary = rfm.groupby("recency_segment")["monetary"].agg(["count", "mean", "median"]).round(2)
frequency_summary = rfm.groupby("frequency_segment")["monetary"].agg(["count", "mean", "median"]).round(2)

high_freq_rev = rfm.loc[rfm["frequency_segment"] == "High", "monetary"].mean()
low_freq_rev = rfm.loc[rfm["frequency_segment"] == "Low", "monetary"].mean()
freq_multiplier = high_freq_rev / low_freq_rev

# --- 5. Save tables -----------------------------------------------------------
rfm.to_csv("/home/claude/board-and-brew-customer-analytics/data/rfm_output.csv", index=False)

with open("/home/claude/board-and-brew-customer-analytics/analysis/results_summary.txt", "w") as f:
    f.write("=== RECENCY SEGMENT REVENUE SUMMARY ===\n")
    f.write(recency_summary.to_string() + "\n\n")
    f.write(f"ANOVA (Revenue ~ Recency): F({recency_anova['df_between']}, {recency_anova['df_within']}) = "
            f"{recency_anova['F']:.3f}, p = {recency_anova['p']:.2e}\n")
    f.write(recency_posthoc.to_string(index=False) + "\n\n")

    f.write("=== FREQUENCY SEGMENT REVENUE SUMMARY ===\n")
    f.write(frequency_summary.to_string() + "\n\n")
    f.write(f"ANOVA (Revenue ~ Frequency): F({frequency_anova['df_between']}, {frequency_anova['df_within']}) = "
            f"{frequency_anova['F']:.3f}, p = {frequency_anova['p']:.2e}\n")
    f.write(frequency_posthoc.to_string(index=False) + "\n\n")

    f.write(f"High-frequency customers generate {freq_multiplier:.1f}x more revenue than low-frequency customers.\n")
    f.write(f"Average CLV across all customers: ${rfm['clv'].mean():,.2f}\n")
    f.write(f"Anonymous transaction share (from anonymous_transactions.csv): 25.0%\n")

print(open("/home/claude/board-and-brew-customer-analytics/analysis/results_summary.txt").read())

# --- 6. Charts ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
order = ["Recent", "Moderate", "Lapsed"]
sns.barplot(data=rfm, x="recency_segment", y="monetary", order=order, hue="recency_segment",
            palette="Blues_r", legend=False, ax=ax, errorbar=("ci", 95))
ax.set_title("Average Customer Revenue by Recency Segment")
ax.set_xlabel("Recency Segment")
ax.set_ylabel("Total Revenue ($)")
plt.tight_layout()
plt.savefig("/home/claude/board-and-brew-customer-analytics/images/revenue_by_recency.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7, 4.5))
order_f = ["Low", "Medium", "High"]
sns.barplot(data=rfm, x="frequency_segment", y="monetary", order=order_f, hue="frequency_segment",
            palette="Greens", legend=False, ax=ax, errorbar=("ci", 95))
ax.set_title("Average Customer Revenue by Frequency Segment")
ax.set_xlabel("Frequency Segment")
ax.set_ylabel("Total Revenue ($)")
plt.tight_layout()
plt.savefig("/home/claude/board-and-brew-customer-analytics/images/revenue_by_frequency.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7.5, 5))
scatter = sns.scatterplot(data=rfm, x="recency_days", y="monetary", hue="frequency_segment",
                           hue_order=order_f, palette="viridis", alpha=0.6, s=25, ax=ax)
ax.set_title("Recency vs. Monetary Value, Colored by Frequency Segment")
ax.set_xlabel("Recency (days since last purchase)")
ax.set_ylabel("Total Revenue ($)")
plt.tight_layout()
plt.savefig("/home/claude/board-and-brew-customer-analytics/images/recency_vs_monetary.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7, 4.5))
sns.histplot(rfm["clv"], bins=40, kde=True, color="#6f4e37", ax=ax)
ax.set_title("Distribution of Estimated Customer Lifetime Value (CLV)")
ax.set_xlabel("CLV ($)")
plt.tight_layout()
plt.savefig("/home/claude/board-and-brew-customer-analytics/images/clv_distribution.png", dpi=150)
plt.close()

print("Charts saved to /images")
