const $ = s => document.querySelector(s);
const fmt = (n, d = 2) => n == null ? "—" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d});
const pct = n => n == null ? "—" : (n * 100).toFixed(1) + "%";
const api = (p, o) => fetch("/api" + p, o).then(async r => {
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail?.[0]?.msg || "Request failed (" + r.status + ")");
  return r.json();
});
const NAMES = {amount: "Amount", old_bal: "Balance before", new_bal: "Balance after", amt_ratio: "Amount vs usual",
  drain: "Share of balance moved", bal_err: "Balance mismatch", hour: "Hour of day", txn_cnt_24h: "Transactions in 24h",
  amt_sum_24h: "Amount sent in 24h", hrs_since_last: "Hours since last", t_TRANSFER: "Is transfer",
  t_CASH_OUT: "Is cash-out", t_PAYMENT: "Is payment", t_CASH_IN: "Is cash-in", t_DEBIT: "Is debit"};

async function loadMetrics() {
  const m = await api("/metrics"), t = m.test;
  const saved = 1 - t.cost_with_model / t.cost_without_model;
  $("#env").textContent = `Database: ${m.database} · Cache: ${m.cache.backend} (${m.cache.hits} hits) · ${fmt(m.rows, 0)} training transactions`;
  $("#kpis").innerHTML = [
    [fmt(t.pr_auc, 3), "Precision-recall AUC on held-out data"],
    [pct(t.recall), `Fraud caught at threshold ${m.threshold} (precision ${pct(t.precision)})`],
    [pct(saved), "Fraud loss avoided vs. no model, after review costs"],
    [m.latency.p99 == null ? "—" : fmt(m.latency.p99) + " ms", `p99 latency over ${m.latency.count} requests`],
  ].map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join("");
  $("#cmp").innerHTML = "<tr><th>Model</th><th class=n>PR-AUC</th><th class=n>ROC-AUC</th></tr>" +
    Object.entries(m.cv).map(([k, v]) => `<tr><td>${k}</td><td class=n>${fmt(v.pr_auc, 3)}</td><td class=n>${fmt(v.roc_auc, 3)}</td></tr>`).join("");
}

async function loadDrift() {
  const d = await api("/drift");
  $("#drift").innerHTML = !d.ready
    ? `<tr><td class="muted">Needs at least 30 scored transactions (${d.n} so far). Send some test traffic.</td></tr>`
    : "<tr><th>Signal</th><th class=n>PSI</th><th>Status</th></tr>" + d.features.map(f =>
      `<tr><td>${NAMES[f.feature] || (f.feature === "score" ? "Fraud score" : f.feature)}</td><td class=n>${f.psi}</td>
       <td class="${f.status.split(" ")[0]}">${f.status}</td></tr>`).join("");
}

async function loadRecent() {
  const r = await api("/transactions/recent");
  $("#recent").innerHTML = r.length
    ? "<tr><th>Customer</th><th>Type</th><th class=n>Amount</th><th class=n>Score</th><th>Decision</th></tr>" + r.map(x =>
      `<tr><td>${x.cust}</td><td>${x.type}</td><td class=n>${fmt(x.amount)}</td><td class=n>${pct(x.score)}</td>
       <td class="tag ${x.decision}">${x.decision}</td></tr>`).join("")
    : `<tr><td class="muted">No transactions scored yet.</td></tr>`;
}

function showResult(r) {
  const max = Math.max(...r.explanation.map(e => Math.abs(e.shap)), .01);
  $("#result").innerHTML = `<h2>Result</h2>
    <div class="verdict"><span class="d ${r.decision}">${r.decision}</span><span>${pct(r.probability)} fraud probability</span></div>
    <div class="facts">Blocks at ${pct(r.threshold)} · scored in ${r.latency_ms} ms${r.cached ? " · served from cache" : ""}</div>
    <b>What drove this score</b>
    <div class="bars">${r.explanation.map(e => `<div class="bar"><span>${NAMES[e.feature] || e.feature}</span>
      <div class="track"><i class="${e.shap > 0 ? "pos" : "neg"}" style="${e.shap > 0 ? "left:50%" : "right:50%"};width:${Math.abs(e.shap) / max * 50}%"></i></div>
      <span>${e.shap > 0 ? "raises" : "lowers"}</span></div>`).join("")}</div>
    <p class="muted">Red bars push toward fraud, green bars push away (SHAP values).</p>`;
}

$("#form").addEventListener("submit", async e => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  for (const k of ["amount", "old_balance", "new_balance"]) f[k] = parseFloat(f[k]);
  try { showResult(await api("/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(f)})); }
  catch (err) { $("#result").innerHTML = `<h2>Result</h2><p class="err">${err.message}</p>`; return; }
  loadRecent(); loadMetrics(); loadDrift();
});

const fill = v => Object.entries(v).forEach(([k, x]) => $(`[name=${k}]`).value = x);
$("#ex-ok").onclick = () => fill({customer_id: "C101", type: "PAYMENT", amount: 420, old_balance: 5200, new_balance: 4780});
$("#ex-bad").onclick = () => fill({customer_id: "C990001", type: "TRANSFER", amount: 185000, old_balance: 185000, new_balance: 0});
$("#sim").onclick = async () => {
  $("#sim").disabled = true; $("#sim").textContent = "Sending…";
  try { await api("/simulate?n=30", {method: "POST"}); } finally { $("#sim").disabled = false; $("#sim").textContent = "Send 30 test transactions"; }
  loadRecent(); loadMetrics(); loadDrift();
};

loadMetrics(); loadDrift(); loadRecent();
