import { useEffect, useMemo, useState } from "react";
import type { Trace } from "./types";

export interface TracePickerProps {
  traces: Pick<Trace, "id" | "name" | "project" | "status" | "started">[];
  baselineTraceId: string;
  candidateTraceId: string;
  onBaselineTraceChange: (traceId: string) => void;
  onCandidateTraceChange: (traceId: string) => void;
  onCompare?: (baselineTraceId: string, candidateTraceId: string) => void;
  disabled?: boolean;
  className?: string;
}

const label = (trace: Pick<Trace, "id" | "name" | "project" | "status" | "started">) => `${trace.name} · ${trace.id}`;

/** Lets a user choose a known trace or paste either trace ID for a manual comparison. */
export function TracePicker({ traces, baselineTraceId, candidateTraceId, onBaselineTraceChange, onCandidateTraceChange, onCompare, disabled = false, className = "" }: TracePickerProps) {
  const [manualBaseline, setManualBaseline] = useState(baselineTraceId);
  const [manualCandidate, setManualCandidate] = useState(candidateTraceId);
  const uniqueTraces = useMemo(() => Array.from(new Map(traces.map(trace => [trace.id, trace])).values()), [traces]);
  useEffect(() => setManualBaseline(baselineTraceId), [baselineTraceId]);
  useEffect(() => setManualCandidate(candidateTraceId), [candidateTraceId]);
  const applyManual = () => {
    const nextBaseline = manualBaseline.trim();
    const nextCandidate = manualCandidate.trim();
    onBaselineTraceChange(nextBaseline);
    onCandidateTraceChange(nextCandidate);
    onCompare?.(nextBaseline, nextCandidate);
  };
  return <section className={`trace-picker ${className}`} aria-label="Trace comparison picker">
    <label>BASELINE TRACE
      <select value={baselineTraceId} disabled={disabled} onChange={event => { setManualBaseline(event.target.value); onBaselineTraceChange(event.target.value); }}>
        <option value="">Choose a loaded trace</option>
        {uniqueTraces.map(trace => <option key={trace.id} value={trace.id}>{label(trace)}</option>)}
      </select>
      <input value={manualBaseline} disabled={disabled} onChange={event => setManualBaseline(event.target.value)} placeholder="or paste baseline trace ID" aria-label="Baseline trace ID" />
    </label>
    <label>CANDIDATE TRACE
      <select value={candidateTraceId} disabled={disabled} onChange={event => { setManualCandidate(event.target.value); onCandidateTraceChange(event.target.value); }}>
        <option value="">Choose a loaded trace</option>
        {uniqueTraces.map(trace => <option key={trace.id} value={trace.id}>{label(trace)}</option>)}
      </select>
      <input value={manualCandidate} disabled={disabled} onChange={event => setManualCandidate(event.target.value)} placeholder="or paste candidate trace ID" aria-label="Candidate trace ID" />
    </label>
    {onCompare && <button type="button" className="dither-button primary" disabled={disabled || !manualBaseline.trim() || !manualCandidate.trim()} onClick={applyManual}>COMPARE TRACES</button>}
  </section>;
}

export default TracePicker;
