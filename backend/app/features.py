import numpy as np

TYPES = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
FEATURES = ["amount", "old_bal", "new_bal", "amt_ratio", "drain", "bal_err", "hour",
            "txn_cnt_24h", "amt_sum_24h", "hrs_since_last"] + ["t_" + t for t in TYPES]

# Behavioural + velocity features computed with SQL window functions (SQLite >= 3.25 and PostgreSQL)
FEATURE_SQL = """
SELECT id, step, type, amount, old_bal, new_bal, is_fraud,
  COUNT(*)    OVER (PARTITION BY cust ORDER BY step RANGE BETWEEN 24 PRECEDING AND CURRENT ROW) AS txn_cnt_24h,
  SUM(amount) OVER (PARTITION BY cust ORDER BY step RANGE BETWEEN 24 PRECEDING AND CURRENT ROW) AS amt_sum_24h,
  AVG(amount) OVER (PARTITION BY cust ORDER BY step, id ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_prev,
  step - LAG(step) OVER (PARTITION BY cust ORDER BY step, id) AS hrs_since_last
FROM transactions WHERE score IS NULL ORDER BY step, id
"""


def add_derived(df):
    df["amt_ratio"] = df.amount / (df.avg_prev.fillna(df.amount) + 1)
    df["drain"] = (df.old_bal - df.new_bal) / (df.old_bal + 1)
    df["bal_err"] = df.old_bal - df.amount - df.new_bal
    df["hour"] = df.step % 24
    df["hrs_since_last"] = df.hrs_since_last.fillna(168).clip(upper=168)
    for t in TYPES:
        df["t_" + t] = (df.type == t).astype(int)
    return df
