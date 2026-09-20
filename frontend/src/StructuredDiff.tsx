import { useMemo } from "react";

export interface StructuredDiffProps {
  baseline: unknown;
  candidate: unknown;
  baselineLabel?: string;
  candidateLabel?: string;
  maxDepth?: number;
  className?: string;
}

type Change = "same" | "added" | "removed" | "changed";

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === "object" && !Array.isArray(value);
const serialise = (value: unknown) => JSON.stringify(value ?? null);
const same = (left: unknown, right: unknown) => serialise(left) === serialise(right);
const renderValue = (value: unknown) => typeof value === "string" ? value : JSON.stringify(value, null, 2) ?? "undefined";

function changeFor(baseline: unknown, candidate: unknown, baselinePresent: boolean, candidatePresent: boolean): Change {
  if (!baselinePresent) return "added";
  if (!candidatePresent) return "removed";
  return same(baseline, candidate) ? "same" : "changed";
}

function DiffNode({ baseline, candidate, baselinePresent, candidatePresent, depth, maxDepth }: {
  baseline: unknown;
  candidate: unknown;
  baselinePresent: boolean;
  candidatePresent: boolean;
  depth: number;
  maxDepth: number;
}) {
  const change = changeFor(baseline, candidate, baselinePresent, candidatePresent);
  const bothRecords = isRecord(baseline) && isRecord(candidate);
  const bothLists = Array.isArray(baseline) && Array.isArray(candidate);
  if (depth >= maxDepth || (!bothRecords && !bothLists)) {
    return <div className={`structured-diff-value ${change}`}>
      {change === "same" ? <code>{renderValue(candidate)}</code> : <><del>{baselinePresent ? renderValue(baseline) : "—"}</del><ins>{candidatePresent ? renderValue(candidate) : "—"}</ins></>}
    </div>;
  }
  const keys = bothLists
    ? Array.from({ length: Math.max(baseline.length, candidate.length) }, (_, index) => String(index))
    : [...new Set([...Object.keys(baseline), ...Object.keys(candidate)])].sort();
  return <div className={`structured-diff-children ${change}`}>{keys.map(key => {
    const oldPresent = Array.isArray(baseline) ? Number(key) in baseline : Object.prototype.hasOwnProperty.call(baseline, key);
    const newPresent = Array.isArray(candidate) ? Number(key) in candidate : Object.prototype.hasOwnProperty.call(candidate, key);
    const oldValue = Array.isArray(baseline) ? baseline[Number(key)] : baseline[key];
    const newValue = Array.isArray(candidate) ? candidate[Number(key)] : candidate[key];
    return <div className="structured-diff-entry" key={key}><b>{bothLists ? `[${key}]` : key}</b><DiffNode baseline={oldValue} candidate={newValue} baselinePresent={oldPresent} candidatePresent={newPresent} depth={depth + 1} maxDepth={maxDepth} /></div>;
  })}</div>;
}

/** Renders an object-aware before/after diff for span I/O, metadata, or raw payloads. */
export function StructuredDiff({ baseline, candidate, baselineLabel = "baseline", candidateLabel = "candidate", maxDepth = 5, className = "" }: StructuredDiffProps) {
  const changed = useMemo(() => !same(baseline, candidate), [baseline, candidate]);
  return <section className={`structured-diff ${changed ? "has-changes" : "unchanged"} ${className}`}>
    <header><span>{baselineLabel}</span><span>{candidateLabel}</span></header>
    <DiffNode baseline={baseline} candidate={candidate} baselinePresent={baseline !== undefined} candidatePresent={candidate !== undefined} depth={0} maxDepth={maxDepth} />
  </section>;
}

export default StructuredDiff;
