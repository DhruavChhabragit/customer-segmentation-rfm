"""
Synthetic transaction data generator for the Board & Brew customer analytics project.

NOTE ON DATA PROVENANCE:
This project recreates the methodology and general statistical patterns of an
MBA customer analytics case study (RFM segmentation, CLV modeling, and ANOVA
testing on coffee-shop transaction data, 2020-2025, N=1,621 identified
customers). The original dataset was proprietary course material and is not
shareable, so this script generates a synthetic dataset with the same shape,
customer count, and behavioral patterns (frequency as the dominant driver of
revenue, recency correlated with lifetime value, ~25% anonymous/unidentified
transactions) so the full analysis pipeline can be run and reproduced end to end.

Output: data/transactions.csv (identified transactions only, ready for analysis)
        data/anonymous_transactions.csv (unidentified walk-in transactions, for context)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N_CUSTOMERS = 1621
START_DATE = datetime(2020, 1, 1)
END_DATE = datetime(2025, 12, 31)
TOTAL_DAYS = (END_DATE - START_DATE).days

# Loyalty tier mix -- frequency is deliberately the dominant lever on revenue,
# matching the original finding that frequency (not recency) drove the most
# variance in customer value.
TIERS = {
    "high":   {"share": 0.25, "visits_per_year": 19, "avg_spend": 9.50, "spend_sd": 2.5},
    "medium": {"share": 0.35, "visits_per_year": 7,  "avg_spend": 8.00, "spend_sd": 2.0},
    "low":    {"share": 0.40, "visits_per_year": 2,  "avg_spend": 7.25, "spend_sd": 1.8},
}

customers = []
transactions = []

customer_id = 1
for tier_name, tier in TIERS.items():
    n_tier = int(round(N_CUSTOMERS * tier["share"]))
    for _ in range(n_tier):
        signup_offset = np.random.randint(0, TOTAL_DAYS - 60)
        signup_date = START_DATE + timedelta(days=int(signup_offset))

        # Some customers churn before the end of the window (more likely for low/medium tiers)
        churn_prob = {"high": 0.10, "medium": 0.30, "low": 0.55}[tier_name]
        if np.random.rand() < churn_prob:
            max_active_days = (END_DATE - signup_date).days
            active_days = np.random.randint(30, max(31, max_active_days))
        else:
            active_days = (END_DATE - signup_date).days
        last_active_date = signup_date + timedelta(days=int(active_days))
        last_active_date = min(last_active_date, END_DATE)

        years_active = max(active_days / 365.25, 0.1)
        n_visits = np.random.poisson(tier["visits_per_year"] * years_active)
        n_visits = max(n_visits, 1)

        visit_days = np.sort(np.random.randint(0, active_days + 1, size=n_visits))
        for vd in visit_days:
            t_date = signup_date + timedelta(days=int(vd))
            amount = max(2.5, np.random.normal(tier["avg_spend"], tier["spend_sd"]))
            transactions.append((customer_id, t_date.date().isoformat(), round(amount, 2)))

        customers.append((customer_id, tier_name, signup_date.date().isoformat(), last_active_date.date().isoformat()))
        customer_id += 1

txn_df = pd.DataFrame(transactions, columns=["customer_id", "transaction_date", "amount"])
cust_df = pd.DataFrame(customers, columns=["customer_id", "loyalty_tier", "signup_date", "last_active_date"])

# ~25% of all transactions at Board & Brew are anonymous / unidentified (no loyalty card
# or account tied to the sale) -- generated separately, not joinable to a customer_id.
n_identified = len(txn_df)
n_anonymous = int(round(n_identified / 0.75 * 0.25))
anon_dates = [
    (START_DATE + timedelta(days=int(d))).date().isoformat()
    for d in np.random.randint(0, TOTAL_DAYS, size=n_anonymous)
]
anon_amounts = np.round(np.maximum(2.5, np.random.normal(7.5, 2.2, size=n_anonymous)), 2)
anon_df = pd.DataFrame({"transaction_date": anon_dates, "amount": anon_amounts})

txn_df.to_csv("/home/claude/board-and-brew-customer-analytics/data/transactions.csv", index=False)
cust_df.to_csv("/home/claude/board-and-brew-customer-analytics/data/customers.csv", index=False)
anon_df.to_csv("/home/claude/board-and-brew-customer-analytics/data/anonymous_transactions.csv", index=False)

print(f"Identified customers: {len(cust_df)}")
print(f"Identified transactions: {len(txn_df)}")
print(f"Anonymous transactions: {len(anon_df)}")
print(f"Total transactions: {len(txn_df) + len(anon_df)}")
print(f"Anonymous share: {len(anon_df) / (len(txn_df) + len(anon_df)):.1%}")
