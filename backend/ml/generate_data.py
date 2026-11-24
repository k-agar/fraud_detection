"""Creates a PaySim-style transaction table (synthetic by default, or load the real PaySim CSV)."""
import argparse
import numpy as np
import pandas as pd
from backend.app.db import engine, init_db
from backend.app.features import TYPES

COLS = ["step", "type", "amount", "cust", "dest", "old_bal", "new_bal", "is_fraud"]


def synth(n=200_000, n_cust=20_000, hours=720, seed=7):
    r = np.random.default_rng(seed)
    t = r.choice(TYPES, n, p=[.34, .30, .22, .10, .04])
    amt = r.lognormal(7.3, 1.2, n)
    out = np.isin(t, ["CASH_OUT", "PAYMENT", "TRANSFER", "DEBIT"])
    old = np.where(out, amt * r.uniform(1.0, 12, n), r.lognormal(9, 1.3, n))
    new = np.where(out, old - amt, old + amt)
    df = pd.DataFrame(dict(step=r.integers(1, hours + 1, n), type=t, amount=amt.round(2),
                           cust="C" + pd.Series(r.integers(0, n_cust, n)).astype(str),
                           dest="M" + pd.Series(r.integers(0, n_cust, n)).astype(str),
                           old_bal=old.round(2), new_bal=new.round(2), is_fraud=0))
    rows = []  # account-takeover bursts: several drains within a few hours
    for _ in range(int(n * .006) // 4):
        c, s0, big = f"C{r.integers(0, n_cust)}", int(r.integers(1, hours - 4)), r.random() < .8
        for _k in range(4):
            a = r.lognormal(10.8 if big else 8.2, .7)
            o = a * r.uniform(1.0, 1.15) if r.random() < .75 else a * r.uniform(1.5, 4)
            rows.append((s0 + int(r.integers(0, 4)), str(r.choice(["TRANSFER", "CASH_OUT"])), round(a, 2), c,
                         f"M{r.integers(0, n_cust)}", round(o, 2), round(o - a, 2), 1))
    df = pd.concat([df, pd.DataFrame(rows, columns=COLS)], ignore_index=True)
    return df.sort_values("step", kind="stable")


def from_csv(path):
    d = pd.read_csv(path).rename(columns=dict(nameOrig="cust", nameDest="dest", oldbalanceOrg="old_bal",
                                              newbalanceOrig="new_bal", isFraud="is_fraud"))
    return d[COLS].sort_values("step", kind="stable")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=200_000)
    p.add_argument("--csv", help="path to the PaySim CSV (6.3M rows) instead of synthetic data")
    a = p.parse_args(argv)
    df = from_csv(a.csv) if a.csv else synth(a.rows)
    init_db(reset=True)
    df.to_sql("transactions", engine, if_exists="append", index=False, chunksize=20_000)
    print(f"loaded {len(df):,} transactions, fraud rate {df.is_fraud.mean():.3%}")


if __name__ == "__main__":
    main()
