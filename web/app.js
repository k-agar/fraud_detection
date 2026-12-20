"use strict";
const $ = id => document.getElementById(id);
const fmt = new Intl.NumberFormat("en-US", {maximumFractionDigits: 2});
const percent = n => Number.isFinite(n) ? (n * 100).toFixed(2) + "%" : "—";
const decimal = n => Number.isFinite(n) ? n.toFixed(3) : "—";
const label = s => String(s).replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase());
const text = (id, value) => { $(id).textContent = value; };
const make = (tag, cls, content) => { const node = document.createElement(tag); if(cls) node.className = cls; if(content != null) node.textContent = content; return node; };
function setPill(id, content, style="neutral"){const node=$(id);node.className="pill "+style;node.textContent=content;}
async function request(path, options){const response=await fetch(path, options);let data;try{data=await response.json();}catch{throw new Error("Service returned an invalid response");}if(!response.ok){throw new Error(typeof data.detail==="string"?data.detail:JSON.stringify(data.detail||"Request failed"));}return data;}
function showNotice(message){const box=$("notice");box.textContent=message;box.hidden=!message;}
function freshSample(){$("transaction-id").value="live-"+crypto.randomUUID();$("event-time").value=new Date().toISOString().slice(0,19);}
function barRow(name, value, maximum, display, color=""){const div=make("div","bar-row");div.append(make("span","",name));const background=make("div","bar-bg");const fill=make("span","bar-fill "+color);fill.style.width=Math.min(100, Math.abs(value)/Math.max(maximum,0.000001)*100)+"%";background.append(fill);div.append(background,make("span","number",display));return div;}
function showScore(result){
  $("assessment-empty").hidden=true;$("assessment-result").hidden=false;
  setPill("decision",result.decision==="review"?"Review":"Allow",result.decision);
  text("risk-value",percent(result.probability));text("threshold",percent(result.threshold));
  $("risk-bar").style.width=Math.min(100,result.probability*100)+"%";
  $("risk-bar").style.background=result.decision==="review"?"#b55a65":"#438471";
  $("threshold-mark").style.left=Math.min(100,result.threshold*100)+"%";
  const el=$("explanation");el.replaceChildren();
  const contributions=result.explanation.contributions, max=Math.max(...contributions.map(x=>Math.abs(x.contribution)),0.001);
  contributions.forEach(x=>el.append(barRow(label(x.feature),x.contribution,max,(x.contribution>=0?"+":"")+x.contribution.toFixed(3),x.contribution>=0?"positive":"negative")));
}
function renderTransactions(rows){
  const table=$("transactions");table.replaceChildren();text("activity-count",rows.length+" shown");
  if(!rows.length){const tr=make("tr");const td=make("td","empty-table","No transactions have been scored yet.");td.colSpan=7;tr.append(td);table.append(tr);return;}
  rows.forEach(r=>{const tr=make("tr");[r.transaction_id,r.account_id,label(r.kind)].forEach(v=>tr.append(make("td","",v)));tr.append(make("td","number",fmt.format(r.amount)),make("td","number",percent(r.probability)));const td=make("td");td.append(make("span","pill "+r.decision,r.decision==="review"?"Review":"Allow"));tr.append(td,make("td","",new Date(r.event_time*1000).toISOString().replace("T"," ").slice(0,19)));table.append(tr);});
}
function renderMetrics(data){
  if(!data.dataset)return;
  text("corpus",fmt.format(data.dataset.feature_rows));text("corpus-detail",label(data.dataset.source)+" · "+fmt.format(data.dataset.fraud_rows)+" fraud labels");
  text("ap",decimal(data.test.average_precision));text("test-detail",fmt.format(data.test.rows)+" held-out rows");
  text("model-name",label(data.selected_model));text("roc",decimal(data.test.roc_auc));
  text("precision",percent(data.test.precision));text("recall",percent(data.test.recall));
  const el=$("model-comparison");el.replaceChildren();
  Object.entries(data.cross_validation).sort((a,b)=>b[1].mean_average_precision-a[1].mean_average_precision).forEach(([name,result])=>el.append(barRow(label(name),result.mean_average_precision,1,decimal(result.mean_average_precision))));
}
function renderDrift(data){
  const el=$("drift");el.replaceChildren();
  if(data.status==="insufficient_data"){setPill("drift-state","Insufficient data");el.className="empty";el.textContent=data.samples+" / 30 minimum transactions scored.";return;}
  el.className="drift-list";setPill("drift-state",label(data.status),data.status);
  data.features.forEach(f=>{const row=make("div","drift-row");row.append(make("span","",label(f.feature)),make("span","number",f.psi.toFixed(3)),make("span","pill "+f.status,label(f.status)));el.append(row);});
}
async function refresh(){
  $("refresh").disabled=true;
  try{
    const [health,summary,recent,metrics,drift]=await Promise.all([request("/health"),request("/v1/summary"),request("/v1/transactions"),request("/v1/metrics"),request("/v1/drift")]);
    $("health-dot").className="status-dot ok";text("health-label","Service online");text("health-detail",label(health.database)+" · "+(health.redis?"Redis active":"Cache disabled"));
    text("scored",fmt.format(summary.scored));text("flagged",fmt.format(summary.review));text("flag-rate","Review rate "+percent(summary.scored?summary.review/summary.scored:0));
    renderTransactions(recent.transactions);renderMetrics(metrics);renderDrift(drift);showNotice("");
  }catch(error){$("health-dot").className="status-dot error";text("health-label","Service unavailable");text("health-detail","Check API connection");showNotice(error.message);}
  finally{$("refresh").disabled=false;}
}
$("score-form").addEventListener("submit",async event=>{
  event.preventDefault();const button=$("submit-score");button.disabled=true;text("form-message","Scoring transaction…");
  const values=Object.fromEntries(new FormData(event.target));values.event_time=Math.round(Date.parse(values.event_time+"Z")/1000);values.amount=Number(values.amount);values.balance_before=Number(values.balance_before);
  try{const result=await request("/v1/score",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(values)});showScore(result);text("form-message",result.cache_hit?"Existing result returned from cache.":"Assessment stored successfully.");await refresh();}
  catch(error){text("form-message",error.message);}
  finally{button.disabled=false;}
});
$("sample").addEventListener("click",freshSample);
$("refresh").addEventListener("click",refresh);
document.querySelectorAll(".nav-link").forEach(link=>link.addEventListener("click",()=>{document.querySelectorAll(".nav-link").forEach(x=>x.classList.remove("active"));link.classList.add("active");}));
freshSample();refresh();
