import { useEffect, useMemo, useState } from "react";
import { StructuredDiff } from "./StructuredDiff";
import type { Span, SpanKind, TraceDiff, TraceDiffRow } from "./types";

export interface TraceDiffViewProps {
  diff: TraceDiff | null;
  loading?: boolean;
  error?: string;
  onOpenTrace?: (traceId: string) => void;
  onSwap?: () => void;
  onBack?: () => void;
  className?: string;
}

type InspectorTab = "io" | "metadata" | "raw";
type KindFilter = "all" | SpanKind;
type ErrorFilter = "all" | "errors";

const fmtDuration = (value: number) => value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
const signedDuration = (value: number) => `${value >= 0 ? "+" : ""}${fmtDuration(value)}`;
const spanName = (row: TraceDiffRow) => row.candidateSpan?.name ?? row.baselineSpan?.name ?? "unmatched span";
const kind = (row: TraceDiffRow) => row.candidateSpan?.kind ?? row.baselineSpan?.kind ?? "custom";
const error = (span?: Span) => span?.error || ["error", "failed", "execution_error", "evaluator_error"].includes(span?.status ?? "");
const preview = (value: unknown) => typeof value === "string" ? value : JSON.stringify(value ?? null);

/** Interactive aligned trace comparison, including a waterfall and structured span inspector. */
export function TraceDiffView({ diff, loading = false, error: failure = "", onOpenTrace, onSwap, onBack, className = "" }: TraceDiffViewProps) {
  const [changedOnly, setChangedOnly] = useState(false);
  const [kindFilter, setKindFilter] = useState<KindFilter>("all");
  const [errorFilter, setErrorFilter] = useState<ErrorFilter>("all");
  const [query, setQuery] = useState("");
  const [selectedRowId, setSelectedRowId] = useState("");
  const [tab, setTab] = useState<InspectorTab>("io");
  useEffect(() => {
    setChangedOnly(false); setKindFilter("all"); setErrorFilter("all"); setQuery(""); setTab("io");
    setSelectedRowId(diff?.rows.find(row => row.change !== "unchanged")?.id ?? diff?.rows[0]?.id ?? "");
  }, [diff?.baselineTraceId, diff?.candidateTraceId]);
  const rows = useMemo(() => (diff?.rows ?? []).filter(row => {
    const text = `${spanName(row)} ${row.baselineSpan?.id ?? ""} ${row.candidateSpan?.id ?? ""} ${kind(row)} ${row.change}`.toLowerCase();
    return (!changedOnly || row.change !== "unchanged") && (kindFilter === "all" || kind(row) === kindFilter) && (errorFilter === "all" || row.errorChanged || error(row.baselineSpan) || error(row.candidateSpan)) && (!query.trim() || text.includes(query.trim().toLowerCase()));
  }), [diff?.rows, changedOnly, kindFilter, errorFilter, query]);
  const selected = diff?.rows.find(row => row.id === selectedRowId) ?? rows[0];

  if (loading) return <section className={`comparison-view trace-diff-view ${className}`}><p className="empty">Loading trace diff…</p></section>;
  if (failure) return <section className={`comparison-view trace-diff-view ${className}`}><p className="error">{failure}</p></section>;
  if (!diff) return <section className={`comparison-view trace-diff-view ${className}`}><p className="empty">Choose a baseline and candidate trace to inspect their execution difference.</p></section>;
  if (diff.state && diff.state !== "compared") return <section className={`comparison-view trace-diff-view ${className}`}><p className="empty">{diff.state.replaceAll("_", " ")}. One or both requested trace records are unavailable.</p></section>;

  const summary = diff.summary;
  const maxTimeline = Math.max(1, ...diff.rows.flatMap(row => [row.baselineSpan ? row.baselineSpan.offset + row.baselineSpan.duration : 0, row.candidateSpan ? row.candidateSpan.offset + row.candidateSpan.duration : 0]));
  return <section className={`comparison-view trace-diff-view ${className}`}>
    <header className="comparison-header"><div><p>TRACE DIFF</p><h1>Aligned execution</h1></div><div className="comparison-identity"><span>BASELINE <b>{diff.baselineTrace?.name ?? diff.baselineTraceId}</b></span><span>CANDIDATE <b>{diff.candidateTrace?.name ?? diff.candidateTraceId}</b></span></div></header>
    <div className="trace-diff-actions">{onBack && <button type="button" className="dither-button" onClick={onBack}>BACK TO RUN</button>}{onSwap && <button type="button" className="dither-button" onClick={onSwap}>SWAP SIDES</button>}<button type="button" className="dither-button" onClick={() => onOpenTrace?.(diff.baselineTraceId)}>OPEN BASELINE</button><button type="button" className="dither-button primary" onClick={() => onOpenTrace?.(diff.candidateTraceId)}>OPEN CANDIDATE</button></div>
    <div className="comparison-summary grid"><Metric label="end-to-end duration" value={signedDuration(summary.durationDelta)} note={`${fmtDuration(summary.baselineDuration)} → ${fmtDuration(summary.candidateDuration)}`} tone={summary.durationDelta > 0 ? "bad" : "good"} /><Metric label="trace cost" value={`${summary.costDelta >= 0 ? "+" : ""}$${summary.costDelta.toFixed(4)}`} note={`$${summary.baselineCost.toFixed(4)} → $${summary.candidateCost.toFixed(4)}`} tone={summary.costDelta > 0 ? "bad" : "good"} /><Metric label="tokens" value={`${summary.inputTokenDelta >= 0 ? "+" : ""}${summary.inputTokenDelta + summary.outputTokenDelta}`} note={`input ${summary.inputTokenDelta >= 0 ? "+" : ""}${summary.inputTokenDelta} · output ${summary.outputTokenDelta >= 0 ? "+" : ""}${summary.outputTokenDelta}`} tone="good" /><Metric label="changed spans" value={String(summary.changedSpanCount)} note={`${summary.addedSpanCount} added · ${summary.removedSpanCount} removed`} tone={summary.changedSpanCount || summary.addedSpanCount || summary.removedSpanCount ? "bad" : "good"} /><Metric label="error changes" value={String(summary.errorChangeCount)} note="error/status/output changes" tone={summary.errorChangeCount ? "bad" : "good"} /><Metric label="span count" value={`${summary.baselineSpanCount} → ${summary.candidateSpanCount}`} note="baseline to candidate" tone="good" /></div>
    <div className="comparison-controls trace-diff-controls"><label><input type="checkbox" checked={changedOnly} onChange={event => setChangedOnly(event.target.checked)} /> CHANGED ONLY</label><label>KIND <select value={kindFilter} onChange={event => setKindFilter(event.target.value as KindFilter)}><option value="all">All kinds</option><option value="llm">LLM</option><option value="tool">Tool</option><option value="custom">Custom</option></select></label><label>ERRORS <select value={errorFilter} onChange={event => setErrorFilter(event.target.value as ErrorFilter)}><option value="all">All spans</option><option value="errors">Errors only</option></select></label><label>SEARCH <input value={query} onChange={event => setQuery(event.target.value)} placeholder="operation or span ID" /></label></div>
    <div className="trace-diff-layout"><div className="trace-diff-table"><div className="trace-diff-table-head"><span>OPERATION</span><span>BASELINE</span><span>CANDIDATE</span><span>DELTA</span></div>{rows.map(row => <button type="button" className={`execution-row ${row.change} ${selected?.id === row.id ? "selected" : ""}`} key={row.id} onClick={() => setSelectedRowId(row.id)}><span><b style={{ paddingInlineStart: `${row.depth * 16}px` }}>{spanName(row)}</b><small>{kind(row)} · {row.match}{row.changeFields.length ? ` · ${row.changeFields.join(", ")}` : ""}</small></span><span><Timing span={row.baselineSpan} max={maxTimeline} /></span><span><Timing span={row.candidateSpan} max={maxTimeline} /></span><span><b>{signedDuration(row.durationDelta)}</b>{row.errorChanged && <small>error changed</small>}</span></button>)}{!rows.length && <p className="empty">No spans match these filters.</p>}</div>{selected && <Inspector row={selected} tab={tab} setTab={setTab} />}</div>
  </section>;
}

function Metric({ label, value, note, tone }: { label: string; value: string; note: string; tone: "good" | "bad" }) { return <article className={`comparison-metric ${tone}`}><span>{label}</span><strong>{value}</strong><small>{note}</small></article>; }

function Timing({ span, max }: { span?: Span; max: number }) {
  if (!span) return <span className="missing">—</span>;
  const left = `${Math.min(100, span.offset / max * 100)}%`;
  const width = `${Math.max(1, Math.min(100, span.duration / max * 100))}%`;
  return <div className="trace-waterfall"><small>+{fmtDuration(span.offset)} · {fmtDuration(span.duration)}</small><i className={`${span.kind} ${error(span) ? "error" : ""}`} style={{ left, width }} /></div>;
}

function Inspector({ row, tab, setTab }: { row: TraceDiffRow; tab: InspectorTab; setTab: (tab: InspectorTab) => void }) {
  const baseline = row.baselineSpan;
  const candidate = row.candidateSpan;
  const rawBaseline = baseline ? { span: baseline, id: baseline.id } : null;
  const rawCandidate = candidate ? { span: candidate, id: candidate.id } : null;
  return <aside className="trace-diff-inspector"><header><div><p>SPAN INSPECTOR</p><h2>{spanName(row)}</h2></div><span className={`change ${row.change}`}>{row.change}</span></header><div className="tabs" role="tablist"><button type="button" role="tab" className={tab === "io" ? "active" : ""} aria-selected={tab === "io"} onClick={() => setTab("io")}>I/O</button><button type="button" role="tab" className={tab === "metadata" ? "active" : ""} aria-selected={tab === "metadata"} onClick={() => setTab("metadata")}>METADATA / ERROR</button><button type="button" role="tab" className={tab === "raw" ? "active" : ""} aria-selected={tab === "raw"} onClick={() => setTab("raw")}>RAW</button></div>{tab === "io" && <div className="trace-diff-io"><section><h3>INPUT</h3><StructuredDiff baseline={baseline?.input} candidate={candidate?.input} /></section><section><h3>OUTPUT</h3><StructuredDiff baseline={baseline?.output} candidate={candidate?.output} /></section></div>}{tab === "metadata" && <StructuredDiff baseline={{ metadata: baseline?.metadata, error: baseline?.error ?? null, status: baseline?.status ?? null }} candidate={{ metadata: candidate?.metadata, error: candidate?.error ?? null, status: candidate?.status ?? null }} />}{tab === "raw" && <StructuredDiff baseline={rawBaseline} candidate={rawCandidate} maxDepth={7} />}</aside>;
}

export default TraceDiffView;
