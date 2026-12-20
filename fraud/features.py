"""Point-in-time features shared by training and online prediction."""
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")
HISTORY_FEATURES = ("count_1h", "count_24h", "amount_1h", "amount_24h", "avg_amount_24h")
FEATURES = (
    "amount", "balance_before", "amount_balance_ratio", "hour_of_day",
    *(f"is_{kind.lower()}" for kind in KINDS),
    *HISTORY_FEATURES,
)
COLUMNS = ("transaction_id", "account_id", "event_time", "kind", "amount", "balance_before", "label")
SQL = (Path(__file__).resolve().parent.parent / "sql" / "features.sql").read_text()


def vector(transaction: dict, history: dict) -> pd.DataFrame:
    """Construct features for a transaction using only strictly earlier events."""
    amount, balance = float(transaction["amount"]), float(transaction["balance_before"])
    row = {
        "amount": amount, "balance_before": balance,
        "amount_balance_ratio": amount / max(balance, 1.0),
        "hour_of_day": (int(transaction["event_time"]) % 86400) / 3600.0,
        **{f"is_{kind.lower()}": int(transaction["kind"] == kind) for kind in KINDS},
        **{name: float(history.get(name) or 0) for name in HISTORY_FEATURES},
    }
    return pd.DataFrame([row], columns=list(FEATURES), dtype=np.float32)
