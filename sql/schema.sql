-- PostgreSQL schema. Partition by event time (UTC Unix seconds).
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id text NOT NULL,
    account_id text NOT NULL,
    event_time bigint NOT NULL CHECK (event_time >= 0),
    kind text NOT NULL CHECK (kind IN ('PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT')),
    amount double precision NOT NULL CHECK (amount >= 0 AND amount < 'Infinity'::float8),
    balance_before double precision NOT NULL CHECK (balance_before >= 0 AND balance_before < 'Infinity'::float8),
    label smallint CHECK (label IS NULL OR label IN (0,1)),
    PRIMARY KEY (event_time, transaction_id)
) PARTITION BY RANGE (event_time);

-- Query by account and time for both online history and the feature export.
CREATE INDEX IF NOT EXISTS transactions_account_time_idx
    ON transactions (account_id, event_time DESC) INCLUDE (amount);
CREATE TABLE IF NOT EXISTS transactions_default PARTITION OF transactions DEFAULT;

-- Row locks serialize requests for a single account; other accounts can progress independently.
CREATE TABLE IF NOT EXISTS account_locks (
    account_id text PRIMARY KEY
);

-- Idempotency is globally enforced here; partitioned transaction PK includes event_time.
CREATE TABLE IF NOT EXISTS scored_transactions (
    transaction_id text PRIMARY KEY,
    payload_hash text NOT NULL,
    account_id text NOT NULL,
    event_time bigint NOT NULL,
    probability double precision NOT NULL,
    flagged boolean NOT NULL,
    response jsonb NOT NULL,
    features jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS scored_created_idx ON scored_transactions (created_at DESC, transaction_id);
CREATE INDEX IF NOT EXISTS scored_account_time_idx ON scored_transactions (account_id, event_time DESC);
