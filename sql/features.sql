-- Both DuckDB (offline) and PostgreSQL accept numeric RANGE frames.
-- Time is Unix seconds, and events at the current timestamp are excluded.
-- Compute windows before filtering labels, so unlabeled past events remain history.
WITH history AS (
    SELECT transaction_id, account_id, event_time, kind, amount, balance_before, label,
           COUNT(*) OVER w1 AS count_1h,
           COUNT(*) OVER w24 AS count_24h,
           COALESCE(SUM(amount) OVER w1, 0) AS amount_1h,
           COALESCE(SUM(amount) OVER w24, 0) AS amount_24h,
           COALESCE(AVG(amount) OVER w24, 0) AS avg_amount_24h
    FROM transactions
    WINDOW
        w1 AS (PARTITION BY account_id ORDER BY event_time RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING),
        w24 AS (PARTITION BY account_id ORDER BY event_time RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING)
)
SELECT transaction_id, event_time, label,
       amount, balance_before,
       amount / GREATEST(balance_before, 1.0) AS amount_balance_ratio,
       MOD(event_time, 86400) / 3600.0 AS hour_of_day,
       CASE WHEN kind = 'PAYMENT' THEN 1 ELSE 0 END AS is_payment,
       CASE WHEN kind = 'TRANSFER' THEN 1 ELSE 0 END AS is_transfer,
       CASE WHEN kind = 'CASH_OUT' THEN 1 ELSE 0 END AS is_cash_out,
       CASE WHEN kind = 'CASH_IN' THEN 1 ELSE 0 END AS is_cash_in,
       CASE WHEN kind = 'DEBIT' THEN 1 ELSE 0 END AS is_debit,
       count_1h, count_24h, amount_1h, amount_24h, avg_amount_24h
FROM history
