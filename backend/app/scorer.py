import threading
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text
from .config import ART_DIR
from .db import engine
from .features import FEATURES, add_derived

_write = threading.Lock()


class Scorer:
    def __init__(self):
        a = joblib.load(ART_DIR / "model.joblib")
        self.model, self.iso, self.thr = a["model"], a["iso"], a["threshold"]
        try:
            import shap
            self.explainer = shap.TreeExplainer(self.model)
        except Exception:
            self.explainer = None

    def clock(self):
        with engine.connect() as c:
            return int(c.execute(text("SELECT COALESCE(MAX(step),1) FROM transactions")).scalar())

    def build(self, tx, step):
        # same features as training, from the customer's history (uses the (cust, step) composite index)
        with engine.connect() as c:
            rows = c.execute(text("SELECT step, amount FROM transactions WHERE cust=:c AND step<=:s "
                                  "ORDER BY step DESC, id DESC LIMIT 200"), {"c": tx["customer_id"], "s": step}).all()
        recent = [r for r in rows if r[0] >= step - 24]
        prev = [r[1] for r in rows[:20]]
        row = dict(step=step, type=tx["type"], amount=tx["amount"], old_bal=tx["old_balance"],
                   new_bal=tx["new_balance"], txn_cnt_24h=len(recent) + 1,
                   amt_sum_24h=sum(r[1] for r in recent) + tx["amount"],
                   avg_prev=float(np.mean(prev)) if prev else np.nan,
                   hrs_since_last=step - rows[0][0] if rows else np.nan)
        return add_derived(pd.DataFrame([row]))

    def score(self, tx):
        step = tx.get("step") or self.clock()
        X = self.build(tx, step)[FEATURES]
        raw = float(self.model.predict_proba(X)[0, 1])
        p = float(self.iso.predict([raw])[0])
        decision = "BLOCK" if p >= self.thr else "REVIEW" if p >= self.thr / 2 else "APPROVE"
        explain = []
        if self.explainer is not None:
            sv = self.explainer.shap_values(X)[0]
            explain = [{"feature": FEATURES[i], "value": float(X.iloc[0, i]), "shap": float(sv[i])}
                       for i in np.argsort(-np.abs(sv))[:6]]
        with _write, engine.begin() as c:
            c.execute(text("INSERT INTO transactions (step,type,amount,cust,dest,old_bal,new_bal,score) "
                           "VALUES (:s,:t,:a,:c,:d,:o,:n,:p)"),
                      dict(s=step, t=tx["type"], a=tx["amount"], c=tx["customer_id"], d=tx.get("dest_id", "M0"),
                           o=tx["old_balance"], n=tx["new_balance"], p=p))
        return {"probability": p, "raw_score": raw, "threshold": self.thr, "decision": decision,
                "step": step, "explanation": explain}
