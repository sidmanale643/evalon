import { useEffect, useMemo, useState } from "react";
import type { CaseChange, EvaluationCase, RunComparison } from "./types";
import { StructuredDiff } from "./StructuredDiff";

export interface RunComparisonViewProps {
  comparison: RunComparison | null;
  loading?: boolean;
  error?: string;
  onSelectCase?: (item: EvaluationCase) => void;
  onOpenTrace?: (traceId: string) => void;
  onOpenTraceDiff?: (baselineTraceId: string, candidateTraceId: string, caseId: string) => void;
  className?: string;
}

type CaseFilter = "all" | CaseChange;

const labels: Record<CaseChange, string> = {
  improved: "improved", regressed: "regressed", fixed: "fixed", newly_failing: "newly failing", unchanged: "unchanged", added: "added", removed: "removed", unknown: "unknown",
};
const pct = (value: number) => `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)}%`;
const signed = (value: number, unit = "") => `${value >= 0 ? "+" : ""}${value.toLocaleString(undefined, { maximumFractionDigits: 2 })}${unit}`;
const outputPreview = (value: unknown) => typeof value === "string" ? value : JSON.stringify(value ?? null);

function CaseStatus({ value }: { value?: string }) { return <span className={`status ${value ?? "pending"}`}><i />{value?.replaceAll("_", " ") ?? "—"}</span>; }

/** Run-level regression summary with case filters, selection, and trace-diff handoff. */
export function RunComparisonView({ comparison, loading = false, error = "", onSelectCase, onOpenTrace, onOpenTraceDiff, className = "" }: RunComparisonViewProps) {
  const [filter, setFilter] = useState<CaseFilter>("all");
  const [query, setQuery] = useState("");
  const [selectedCaseId, setSelectedCaseId] = useState("");
  useEffect(() => {
    setFilter("all");
    setQuery("");
    setSelectedCaseId(comparison?.cases.find(item => item.change !== "unchanged")?.caseId ?? comparison?.cases[0]?.caseId ?? "");
  }, [comparison?.baselineRunId, comparison?.candidateRunId]);
  const cases = useMemo(() => (comparison?.cases ?? []).filter(item => {
    const haystack = `${item.caseId} ${item.change} ${item.baselineStatus ?? ""} ${item.candidateStatus ?? ""}`.toLowerCase();
    return (filter === "all" || item.change === filter) && (!query.trim() || haystack.includes(query.trim().toLowerCase()));
  }), [comparison?.cases, filter, query]);
  const selected = comparison?.cases.find(item => item.caseId === selectedCaseId) ?? cases[0];
  const select = (item: EvaluationCase) => { setSelectedCaseId(item.caseId); onSelectCase?.(item); };

  if (loading) return <section className={`comparison-view run-comparison-view ${className}`}><p className="empty">Loading run comparison…</p></section>;
  if (error) return <section className={`comparison-view run-comparison-view ${className}`}><p className="error">{error}</p></section>;
  if (!comparison) return <section className={`comparison-view run-comparison-view ${className}`}><p className="empty">Choose a baseline and candidate evaluation run to compare cases.</p></section>;
  if (comparison.state && comparison.state !== "compared") return <section className={`comparison-view run-comparison-view ${className}`}><p className="empty">{comparison.warnings[0]?.message ?? "No baseline is configured for this evaluation run."}</p></section>;

  const counts = comparison.cases.reduce<Record<CaseChange, number>>((all, item) => ({ ...all, [item.change]: (all[item.change] ?? 0) + 1 }), {} as Record<CaseChange, number>);
  const metrics = comparison.metrics;
  return <section className={`comparison-view run-comparison-view ${className}`}>
    <header className="comparison-header"><div><p>RUN COMPARISON</p><h1>Candidate against baseline</h1></div><div className="comparison-identity"><span>BASELINE <b>{comparison.baselineRunId}</b></span><span>CANDIDATE <b>{comparison.candidateRunId}</b></span></div></header>
    {comparison.datasetVersionsDiffer && <p className="comparison-warning">The runs used different dataset versions. Case alignment is still based on stable case IDs.</p>}
    {comparison.warnings.map(warning => <p className="comparison-warning" key={warning.code}>{warning.message}</p>)}
    <div className="comparison-summary grid">
      <Metric label="pass rate" value={pct(metrics.passRateDelta)} note="candidate minus baseline" tone={metrics.passRateDelta < 0 ? "bad" : "good"} />
      <Metric label="candidate latency" value={signed(metrics.candidateLatencyDeltaMs, " ms")} note="average per case" tone={metrics.candidateLatencyDeltaMs > 0 ? "bad" : "good"} />
      <Metric label="candidate cost" value={signed(metrics.candidateCostDelta, " USD")} note="run total" tone={metrics.candidateCostDelta > 0 ? "bad" : "good"} />
      <Metric label="changed cases" value={String((counts.regressed ?? 0) + (counts.newly_failing ?? 0) + (counts.fixed ?? 0) + (counts.improved ?? 0))} note={`${counts.newly_failing ?? 0} newly failing`} tone={(counts.regressed ?? 0) + (counts.newly_failing ?? 0) ? "bad" : "good"} />
    </div>
    <div className="comparison-controls"><label>CASE CHANGE <select value={filter} onChange={event => setFilter(event.target.value as CaseFilter)}><option value="all">All cases ({comparison.cases.length})</option>{Object.entries(labels).map(([value, label]) => <option value={value} key={value}>{label} ({counts[value as CaseChange] ?? 0})</option>)}</select></label><label>SEARCH <input value={query} onChange={event => setQuery(event.target.value)} placeholder="case id or status" /></label></div>
    <div className="comparison-case-layout">
      <div className="comparison-case-list" role="listbox" aria-label="Compared evaluation cases">{cases.map(item => <button type="button" key={item.caseId} role="option" aria-selected={selected?.caseId === item.caseId} className={`comparison-case ${selected?.caseId === item.caseId ? "selected" : ""} ${item.change}`} onClick={() => select(item)}><b>{item.caseId}</b><span>{labels[item.change]}</span><small><CaseStatus value={item.baselineStatus} /> → <CaseStatus value={item.candidateStatus} /></small></button>)}{!cases.length && <p className="empty">No cases match this filter.</p>}</div>
      {selected && <CaseDetail item={selected} onOpenTrace={onOpenTrace} onOpenTraceDiff={onOpenTraceDiff} />}
    </div>
  </section>;
}

function Metric({ label, value, note, tone }: { label: string; value: string; note: string; tone: "good" | "bad" }) { return <article className={`comparison-metric ${tone}`}><span>{label}</span><strong>{value}</strong><small>{note}</small></article>; }

function CaseDetail({ item, onOpenTrace, onOpenTraceDiff }: { item: EvaluationCase; onOpenTrace?: (traceId: string) => void; onOpenTraceDiff?: (baselineTraceId: string, candidateTraceId: string, caseId: string) => void }) {
  const baselineTraceId = item.baselineTraceId;
  const candidateTraceId = item.candidateTraceId;
  return <article className="comparison-case-detail"><header><div><p>CASE</p><h2>{item.caseId}</h2></div><span className={`change ${item.change}`}>{labels[item.change]}</span></header><div className="comparison-statuses"><div>BASELINE <CaseStatus value={item.baselineStatus} /></div><div>CANDIDATE <CaseStatus value={item.candidateStatus} /></div></div>{item.input !== undefined && <div><h3>INPUT</h3><pre>{outputPreview(item.input)}</pre></div>}<div className="comparison-outputs"><div><h3>BASELINE OUTPUT</h3><pre>{outputPreview(item.baselineOutput)}</pre></div><div><h3>CANDIDATE OUTPUT</h3><pre>{outputPreview(item.candidateOutput)}</pre></div></div>{item.evaluatorChanges.length > 0 && <div><h3>EVALUATORS</h3><ul>{item.evaluatorChanges.map(change => <li key={`${change.name}-${change.version ?? ""}`}><b>{change.name}</b> <CaseStatus value={change.baselineStatus} /> → <CaseStatus value={change.candidateStatus} /></li>)}</ul></div>}<footer>{baselineTraceId && <button type="button" className="dither-button" onClick={() => onOpenTrace?.(baselineTraceId)}>OPEN BASELINE TRACE</button>}{candidateTraceId && <button type="button" className="dither-button" onClick={() => onOpenTrace?.(candidateTraceId)}>OPEN CANDIDATE TRACE</button>}{baselineTraceId && candidateTraceId && <button type="button" className="dither-button primary" onClick={() => onOpenTraceDiff?.(baselineTraceId, candidateTraceId, item.caseId)}>TRACE DIFF</button>}</footer></article>;
}

export default RunComparisonView;
