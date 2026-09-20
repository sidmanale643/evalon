import type {
  CaseChange,
  ClusterResult,
  ClusterRunOptions,
  Dataset,
  EvaluationCase,
  EvaluationRun,
  EvaluationRunDetail,
  EvaluatorChange,
  Judge,
  JudgeCatalog,
  Project,
  RunComparison,
  Span,
  SpanKind,
  Status,
  Trace,
  TraceDiff,
  TraceDiffChange,
  TraceDiffRow,
} from "./types";

type ApiRecord = Record<string, unknown>;
type TraceSummary = { id: string; project: string; name: string; session: string; started: string; duration: number; cost: number; status: Trace["status"] };

const statuses = new Set<Status>(["ok", "success", "error", "running", "pending", "passed", "failed", "execution_error", "evaluator_error", "cancelled", "skipped"]);
const caseChanges = new Set<CaseChange>(["improved", "regressed", "fixed", "newly_failing", "unchanged", "added", "removed"]);
const traceChanges = new Set<TraceDiffChange>(["unchanged", "changed", "added", "removed"]);

const record = (value: unknown): ApiRecord => value && typeof value === "object" && !Array.isArray(value) ? value as ApiRecord : {};
const list = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const text = (value: unknown, fallback = ""): string => typeof value === "string" ? value : value == null ? fallback : String(value);
const number = (value: unknown, fallback = 0): number => typeof value === "number" && Number.isFinite(value) ? value : typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value)) ? Number(value) : fallback;
const pick = (value: ApiRecord, names: string[]): unknown => names.find(name => value[name] !== undefined) ? value[names.find(name => value[name] !== undefined)!] : undefined;
const asStatus = (value: unknown, fallback: Status = "pending"): Status => statuses.has(text(value).toLowerCase() as Status) ? text(value).toLowerCase() as Status : fallback;
const asKind = (value: unknown): SpanKind => ["llm", "tool"].includes(text(value).toLowerCase()) ? text(value).toLowerCase() as SpanKind : "custom";
const currency = (value: unknown) => `$${number(value).toFixed(4)}`;
const has = (value: ApiRecord, key: string) => Object.prototype.hasOwnProperty.call(value, key);

function metadata(value: unknown): Record<string, string> {
  return Object.fromEntries(Object.entries(record(value)).map(([key, item]) => [key, typeof item === "string" ? item : JSON.stringify(item)]));
}

export function normalizeSpan(value: unknown, traceStarted?: string): Span {
  const span = record(value);
  const started = Date.parse(text(pick(span, ["started_at", "started", "start_time"])));
  const traceStart = Date.parse(traceStarted ?? "");
  return {
    id: text(pick(span, ["id", "span_id"]), "unknown-span"),
    name: text(pick(span, ["name", "operation", "label"]), "unnamed operation"),
    kind: asKind(pick(span, ["kind", "span_kind", "type"])),
    parent: text(pick(span, ["parent", "parent_span_id", "parent_id"])) || undefined,
    status: asStatus(pick(span, ["status", "state"])),
    duration: number(pick(span, ["duration", "duration_ms", "latency_ms"])),
    offset: Number.isFinite(started) && Number.isFinite(traceStart) ? Math.max(0, started - traceStart) : number(pick(span, ["offset", "offset_ms", "start_offset_ms"])),
    input: pick(span, ["input", "request", "input_json"]),
    output: pick(span, ["output", "response", "output_json"]),
    metadata: metadata(pick(span, ["metadata", "attributes"])),
    error: text(pick(span, ["error", "error_message"])) || undefined,
  };
}

export function normalizeTrace(value: unknown): Trace {
  const trace = record(value);
  const started = text(pick(trace, ["started", "started_at", "created_at"]), "—");
  const rawEvents = list(pick(trace, ["events", "event_stream"]));
  return {
    id: text(pick(trace, ["id", "trace_id"]), "unknown-trace"),
    project: text(pick(trace, ["project", "project_id"]), "—"),
    name: text(pick(trace, ["name", "trace_name", "operation"]), "unnamed trace"),
    session: text(pick(trace, ["session", "session_id"]), "—"),
    started,
    duration: number(pick(trace, ["duration", "duration_ms", "latency_ms"])),
    status: asStatus(pick(trace, ["status", "state"])),
    model: text(record(pick(trace, ["metadata", "attributes"])).model, "—"),
    cost: currency(pick(trace, ["cost", "cost_usd", "total_cost"])),
    input: pick(trace, ["input", "request", "input_json"]),
    output: pick(trace, ["output", "response", "output_json"]),
    events: rawEvents.map(item => {
      const event = record(item);
      return `${text(pick(event, ["timestamp", "at", "created_at"]), "—")} ${text(pick(event, ["type", "name", "event"]), "event")}`;
    }),
    spans: list(pick(trace, ["spans", "span_records"])).map(item => normalizeSpan(item, started)),
  };
}

function normalizeRun(value: unknown): EvaluationRun {
  const run = record(value);
  const suite = record(run.suite);
  const dataset = record(run.dataset);
  return {
    id: text(pick(run, ["id", "run_id"])),
    project: text(pick(run, ["project", "project_id"]), "—"),
    suite: text(pick(run, ["suite_name", "name"]), typeof run.suite === "string" ? run.suite : text(suite.name, "—")),
    suiteId: text(pick(run, ["suite_id", "suiteId"]), text(suite.id)) || undefined,
    dataset: text(pick(run, ["dataset_name"]), text(dataset.name, text(run.dataset_id, "—"))),
    score: number(pick(run, ["aggregate_score", "score", "pass_rate"])),
    passed: number(pick(run, ["passed", "passed_cases"])),
    total: number(pick(run, ["total", "total_cases", "case_count"])),
    status: asStatus(pick(run, ["status", "state"])),
    created: text(pick(run, ["created", "created_at", "started_at"]), "—"),
    target: text(pick(run, ["target", "target_ref", "target_callable"]), text(suite.target_ref, "—")),
    baselineRunId: text(pick(run, ["baseline_run_id", "baselineRunId"])) || undefined,
    suiteBaselineRunId: text(pick(run, ["suite_baseline_id", "suiteBaselineRunId"])) || undefined,
    comparisonBaselineId: text(pick(run, ["comparison_baseline_id", "comparisonBaselineId"])) || undefined,
    comparisonBaselineSource: text(pick(run, ["comparison_baseline_source", "comparisonBaselineSource"])) || undefined,
    isBaseline: Boolean(pick(run, ["is_baseline", "isBaseline"])),
    candidateTrace: text(pick(run, ["candidate_trace", "candidate_trace_id"])) || undefined,
    judgeTrace: text(pick(run, ["judge_trace", "judge_trace_id"])) || undefined,
  };
}

function normalizeEvaluatorChange(value: unknown): EvaluatorChange {
  const change = record(value);
  return {
    name: text(pick(change, ["name", "evaluator_name"]), "unnamed evaluator"),
    version: text(pick(change, ["version", "evaluator_version"])) || undefined,
    baselineStatus: has(change, "baseline_status") ? asStatus(change.baseline_status) : undefined,
    candidateStatus: has(change, "candidate_status") ? asStatus(change.candidate_status) : undefined,
    baselineScore: has(change, "baseline_score") ? number(change.baseline_score) : null,
    candidateScore: has(change, "candidate_score") ? number(change.candidate_score) : null,
  };
}

function normalizeCase(value: unknown): EvaluationCase {
  const item = record(value);
  const traces = record(item.traces);
  const baselineLink = record(traces.baseline);
  const candidateLink = record(traces.candidate);
  const rawChange = text(pick(item, ["change", "outcome", "classification"])).toLowerCase();
  return {
    id: text(pick(item, ["id", "case_run_id", "case_id"])),
    caseId: text(pick(item, ["case_id", "id"]), "unknown-case"),
    change: caseChanges.has(rawChange as CaseChange) ? rawChange as CaseChange : "unknown",
    baselineStatus: has(item, "baseline_status") ? asStatus(item.baseline_status) : undefined,
    candidateStatus: has(item, "candidate_status") ? asStatus(item.candidate_status) : undefined,
    baselineScore: has(item, "baseline_score") ? number(item.baseline_score) : null,
    candidateScore: has(item, "candidate_score") ? number(item.candidate_score) : null,
    baselineOutput: pick(item, ["baseline_output", "baseline_response"]),
    candidateOutput: pick(item, ["candidate_output", "candidate_response", "output"]),
    baselineTraceId: text(pick(item, ["baseline_trace_id", "baselineTraceId"]), text(baselineLink.id)) || undefined,
    candidateTraceId: text(pick(item, ["candidate_trace_id", "candidateTraceId", "trace_id"]), text(candidateLink.id)),
    baselineJudgeTraceIds: list(pick(item, ["baseline_judge_trace_ids", "baselineJudgeTraceIds"])).map(traceId => text(traceId)).filter(Boolean),
    candidateJudgeTraceIds: list(pick(item, ["candidate_judge_trace_ids", "candidateJudgeTraceIds"])).map(traceId => text(traceId)).filter(Boolean),
    evaluatorChanges: list(pick(item, ["evaluator_changes", "evaluatorChanges", "results"])).map(normalizeEvaluatorChange),
    input: pick(item, ["input", "case_input"]),
    metadata: record(pick(item, ["metadata", "case_metadata"])),
  };
}

export function normalizeRunDetail(value: unknown): EvaluationRunDetail {
  const raw = record(value);
  const run = normalizeRun(raw);
  return {
    ...run,
    baselineRunId: text(pick(raw, ["baseline_run_id", "baselineRunId"])) || undefined,
    suiteId: text(pick(raw, ["suite_id", "suiteId"])) || undefined,
    datasetVersionId: text(pick(raw, ["dataset_version_id", "datasetVersionId"])) || undefined,
    caseRuns: list(pick(raw, ["cases", "case_runs", "caseRuns"])).map(normalizeCase),
    metadata: record(pick(raw, ["metadata", "environment"])),
  };
}

export function normalizeRunComparison(value: unknown): RunComparison {
  const raw = record(value);
  return {
    state: text(raw.state) || undefined,
    baselineSource: text(pick(raw, ["baseline_source", "baselineSource"])) || undefined,
    warnings: list(raw.warnings).map(item => { const warning = record(item); return { code: text(warning.code, "warning"), message: text(warning.message, "Comparison configuration changed.") }; }),
    baselineRunId: text(pick(raw, ["baseline_run_id", "baselineRunId"])),
    candidateRunId: text(pick(raw, ["candidate_run_id", "candidateRunId"])),
    baselineDatasetVersionId: text(pick(raw, ["baseline_dataset_version_id", "baselineDatasetVersionId"])) || undefined,
    candidateDatasetVersionId: text(pick(raw, ["candidate_dataset_version_id", "candidateDatasetVersionId"])) || undefined,
    datasetVersionsDiffer: Boolean(pick(raw, ["dataset_versions_differ", "datasetVersionsDiffer"])),
    metrics: {
      passRateDelta: number(pick(raw, ["pass_rate_delta", "passRateDelta"])),
      candidateCostDelta: number(pick(raw, ["candidate_cost_delta", "candidateCostDelta"])),
      judgeCostDelta: number(pick(raw, ["judge_cost_delta", "judgeCostDelta"])),
      judgePassRateDelta: number(pick(raw, ["judge_pass_rate_delta", "judgePassRateDelta"])),
      candidateLatencyDeltaMs: number(pick(raw, ["candidate_latency_delta_ms", "candidateLatencyDeltaMs"])),
      judgeLatencyDeltaMs: number(pick(raw, ["judge_latency_delta_ms", "judgeLatencyDeltaMs"])),
      inputTokenDelta: number(pick(raw, ["input_token_delta", "inputTokenDelta"])),
      outputTokenDelta: number(pick(raw, ["output_token_delta", "outputTokenDelta"])),
    },
    cases: list(pick(raw, ["cases", "case_comparisons", "caseComparisons"])).map(normalizeCase),
  };
}

function same(value: unknown, other: unknown) { return JSON.stringify(value ?? null) === JSON.stringify(other ?? null); }

function traceRow(value: unknown, baselineStarted?: string, candidateStarted?: string): TraceDiffRow {
  const row = record(value);
  const baselineRaw = pick(row, ["baseline_span", "baseline", "old_span"]);
  const candidateRaw = pick(row, ["candidate_span", "candidate", "new_span"]);
  const baselineSpan = baselineRaw ? normalizeSpan(baselineRaw, baselineStarted) : undefined;
  const candidateSpan = candidateRaw ? normalizeSpan(candidateRaw, candidateStarted) : undefined;
  const inferredChange: TraceDiffChange = !baselineSpan ? "added" : !candidateSpan ? "removed" : same(baselineRaw, candidateRaw) ? "unchanged" : "changed";
  const rawChange = text(pick(row, ["functional_change", "change", "status", "classification"])).toLowerCase();
  const timing = record(row.timing);
  return {
    id: text(pick(row, ["id", "alignment_id"]), `${baselineSpan?.id ?? "new"}:${candidateSpan?.id ?? "old"}`),
    baselineSpan,
    candidateSpan,
    change: traceChanges.has(rawChange as TraceDiffChange) ? rawChange as TraceDiffChange : inferredChange,
    match: text(row.state) === "matched" ? "name" : ["id", "position", "name", "unmatched"].includes(text(pick(row, ["match", "matched_by"]))) ? text(pick(row, ["match", "matched_by"])) as TraceDiffRow["match"] : "unmatched",
    depth: number(row.depth),
    changeFields: list(pick(row, ["change_fields", "changeFields"])).map(item => text(item)).filter(Boolean),
    durationDelta: number(pick(row, ["duration_delta", "duration_delta_ms"]), number(pick(timing, ["delta_ms", "delta"]), (candidateSpan?.duration ?? 0) - (baselineSpan?.duration ?? 0))),
    offsetDelta: number(pick(row, ["offset_delta", "offset_delta_ms"]), (candidateSpan?.offset ?? 0) - (baselineSpan?.offset ?? 0)),
    errorChanged: Boolean(pick(row, ["error_changed", "errorChanged"])) || (baselineSpan?.error ?? "") !== (candidateSpan?.error ?? ""),
    inputChanged: Boolean(pick(row, ["input_changed", "inputChanged"])) || !same(baselineSpan?.input, candidateSpan?.input),
    outputChanged: Boolean(pick(row, ["output_changed", "outputChanged"])) || !same(baselineSpan?.output, candidateSpan?.output),
    metadataChanged: Boolean(pick(row, ["metadata_changed", "metadataChanged"])) || !same(baselineSpan?.metadata, candidateSpan?.metadata),
  };
}

function fallbackRows(baseline: Trace, candidate: Trace): TraceDiffRow[] {
  const used = new Set<string>();
  const rows = baseline.spans.map((baselineSpan, index) => {
    const candidateSpan = candidate.spans.find(item => !used.has(item.id) && item.id === baselineSpan.id)
      ?? candidate.spans.find(item => !used.has(item.id) && item.name === baselineSpan.name && item.kind === baselineSpan.kind)
      ?? candidate.spans[index];
    if (candidateSpan) used.add(candidateSpan.id);
    return traceRow({ id: `${baselineSpan.id}:${candidateSpan?.id ?? "removed"}`, baseline_span: baselineSpan, candidate_span: candidateSpan, match: candidateSpan?.id === baselineSpan.id ? "id" : candidateSpan ? "position" : "unmatched" }, baseline.started, candidate.started);
  });
  for (const candidateSpan of candidate.spans) if (!used.has(candidateSpan.id)) rows.push(traceRow({ id: `added:${candidateSpan.id}`, candidate_span: candidateSpan, match: "unmatched" }, baseline.started, candidate.started));
  return rows;
}

export function normalizeTraceDiff(value: unknown): TraceDiff {
  const raw = record(value);
  const root = record(raw.root);
  const baselineRaw = pick(raw, ["baseline_trace", "old_trace"]) ?? root.baseline;
  const candidateRaw = pick(raw, ["candidate_trace", "new_trace"]) ?? root.candidate;
  const baselineTrace = baselineRaw ? normalizeTrace({ ...record(baselineRaw), input: record(root.io).baseline_input, output: record(root.io).baseline_output }) : undefined;
  const candidateTrace = candidateRaw ? normalizeTrace({ ...record(candidateRaw), input: record(root.io).candidate_input, output: record(root.io).candidate_output }) : undefined;
  const rawRows = list(pick(raw, ["rows", "spans", "aligned_spans", "alignments"]));
  const rows = rawRows.length ? rawRows.map(item => traceRow(item, baselineTrace?.started, candidateTrace?.started)) : baselineTrace && candidateTrace ? fallbackRows(baselineTrace, candidateTrace) : [];
  if (baselineTrace) baselineTrace.spans = rows.flatMap(row => row.baselineSpan ? [row.baselineSpan] : []);
  if (candidateTrace) candidateTrace.spans = rows.flatMap(row => row.candidateSpan ? [row.candidateSpan] : []);
  const summary = record(pick(raw, ["summary", "metrics"]));
  const spanSummary = record(raw.span_summary);
  const timing = record(raw.timing);
  const cost = record(raw.cost);
  const tokens = record(raw.tokens);
  const inputTokens = record(tokens.input);
  const outputTokens = record(tokens.output);
  return {
    state: text(raw.state) || undefined,
    baselineTraceId: text(pick(raw, ["baseline_trace_id", "baselineTraceId"]), baselineTrace?.id ?? ""),
    candidateTraceId: text(pick(raw, ["candidate_trace_id", "candidateTraceId"]), candidateTrace?.id ?? ""),
    baselineTrace,
    candidateTrace,
    summary: {
      baselineDuration: number(pick(summary, ["baseline_duration", "baseline_duration_ms"]), number(timing.baseline, baselineTrace?.duration ?? 0)),
      candidateDuration: number(pick(summary, ["candidate_duration", "candidate_duration_ms"]), number(timing.candidate, candidateTrace?.duration ?? 0)),
      durationDelta: number(pick(summary, ["duration_delta", "duration_delta_ms"]), number(timing.delta, (candidateTrace?.duration ?? 0) - (baselineTrace?.duration ?? 0))),
      baselineCost: number(pick(summary, ["baseline_cost"]), number(cost.baseline)),
      candidateCost: number(pick(summary, ["candidate_cost"]), number(cost.candidate)),
      costDelta: number(pick(summary, ["cost_delta"]), number(cost.delta)),
      baselineInputTokens: number(pick(summary, ["baseline_input_tokens"]), number(inputTokens.baseline)),
      candidateInputTokens: number(pick(summary, ["candidate_input_tokens"]), number(inputTokens.candidate)),
      inputTokenDelta: number(pick(summary, ["input_token_delta"]), number(inputTokens.delta)),
      baselineOutputTokens: number(pick(summary, ["baseline_output_tokens"]), number(outputTokens.baseline)),
      candidateOutputTokens: number(pick(summary, ["candidate_output_tokens"]), number(outputTokens.candidate)),
      outputTokenDelta: number(pick(summary, ["output_token_delta"]), number(outputTokens.delta)),
      baselineSpanCount: number(pick(summary, ["baseline_span_count"]), number(spanSummary.baseline_count, baselineTrace?.spans.length ?? rows.filter(row => row.baselineSpan).length)),
      candidateSpanCount: number(pick(summary, ["candidate_span_count"]), number(spanSummary.candidate_count, candidateTrace?.spans.length ?? rows.filter(row => row.candidateSpan).length)),
      changedSpanCount: number(pick(summary, ["changed_span_count"]), number(spanSummary.changed, rows.filter(row => row.change === "changed").length)),
      addedSpanCount: number(pick(summary, ["added_span_count"]), number(spanSummary.added, rows.filter(row => row.change === "added").length)),
      removedSpanCount: number(pick(summary, ["removed_span_count"]), number(spanSummary.removed, rows.filter(row => row.change === "removed").length)),
      errorChangeCount: number(pick(summary, ["error_change_count"]), rows.filter(row => row.errorChanged).length),
    },
    rows,
    raw,
  };
}

export async function loadTrace(traceId: string): Promise<Trace> {
  const response = await fetch(`/api/traces/${encodeURIComponent(traceId)}`);
  if (!response.ok) throw new Error(`Could not load trace ${traceId}`);
  return normalizeTrace(await response.json());
}

export async function loadEvaluationRun(runId: string): Promise<EvaluationRunDetail> {
  const response = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}`);
  if (!response.ok) throw new Error(`Could not load evaluation run ${runId}`);
  return normalizeRunDetail(await response.json());
}

export async function loadRunComparison(candidateRunId: string, baselineRunId?: string): Promise<RunComparison> {
  const query = new URLSearchParams();
  if (baselineRunId) query.set("baseline_id", baselineRunId);
  const suffix = query.size ? `?${query}` : "";
  const response = await fetch(`/api/eval-runs/${encodeURIComponent(candidateRunId)}/comparison${suffix}`);
  if (!response.ok) throw new Error(`Could not compare evaluation runs (${response.status})`);
  return normalizeRunComparison(await response.json());
}

export async function setEvaluationBaseline(runId: string): Promise<{ runId: string; baselineRunId?: string }> {
  const response = await fetch(`/api/eval-runs/${encodeURIComponent(runId)}/baseline`, { method: "POST" });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(text(record(payload).detail, `Could not set evaluation baseline (${response.status})`));
  const body = record(payload);
  return { runId: text(pick(body, ["run_id", "id"]), runId), baselineRunId: text(pick(body, ["baseline_run_id", "baseline_id"])) || undefined };
}

export async function loadTraceDiff(baselineTraceId: string, candidateTraceId: string): Promise<TraceDiff> {
  const query = new URLSearchParams({ baseline_trace_id: baselineTraceId, candidate_trace_id: candidateTraceId });
  const response = await fetch(`/api/trace-diff?${query}`);
  if (!response.ok) throw new Error(`Could not compare traces (${response.status})`);
  return normalizeTraceDiff(await response.json());
}

export async function loadDatabase(): Promise<{ projects: Project[]; traces: Trace[]; runs: EvaluationRun[]; datasets: Dataset[]; judges: Judge[] }> {
  const response = await Promise.all([fetch("/api/projects"), fetch("/api/traces"), fetch("/api/evaluations")]);
  for (const item of response) if (!item.ok) throw new Error(`API request failed (${item.status})`);
  const [projectsRaw, summariesRaw, evaluationsRaw] = await Promise.all(response.map(item => item.json())) as [unknown, unknown, unknown];
  const summaries = list(summariesRaw);
  const details = await Promise.all(summaries.map(item => {
    const id = text(record(item).id);
    return id ? loadTrace(id) : Promise.resolve(normalizeTrace(item));
  }));
  const evaluations = record(evaluationsRaw);
  return {
    projects: list(projectsRaw).map(item => {
      const project = record(item);
      return { ...project, id: text(project.id), name: text(project.name), traces: number(project.traces), errors: number(project.errors), status: asStatus(project.status), latency: project.latency ? `${Math.round(number(project.latency))} ms` : "—", cost: currency(project.cost) } as Project;
    }),
    traces: details,
    runs: list(pick(evaluations, ["runs", "evaluation_runs"])).map(normalizeRun),
    datasets: list(evaluations.datasets).map(item => { const dataset = record(item); const meta = record(dataset.metadata); return { id: text(dataset.id), name: text(dataset.name), cases: number(dataset.cases), updated: text(dataset.updated_at), project: text(meta.project, "—"), target: text(meta.target_ref, "—"), description: text(dataset.description) }; }),
    judges: list(evaluations.judges).map(item => { const judge = record(item); const meta = record(judge.metadata); return { id: text(judge.id), name: text(judge.name), project: text(meta.project, "—"), type: "LLM JUDGE", status: "ok", version: text(judge.version), provider: text(judge.provider), model: text(judge.model), rubric: text(judge.rubric), description: text(judge.rubric), configuration: JSON.stringify({ provider: judge.provider, model: judge.model, rubric: judge.rubric }, null, 2) }; }),
  };
}

export async function loadJudgeCatalog(): Promise<JudgeCatalog> {
  const response = await fetch("/api/judge-catalog");
  if (!response.ok) throw new Error(`Could not load judge catalog (${response.status})`);
  return response.json() as Promise<JudgeCatalog>;
}

export async function loadTraceClusters(project: string, allStatuses = false, status = "error"): Promise<ClusterResult> {
  const query = new URLSearchParams({ project, all_statuses: String(allStatuses) });
  if (!allStatuses) query.set("status", status);
  const response = await fetch(`/api/trace-clusters?${query}`);
  if (!response.ok) throw new Error(`Could not load trace clusters (${response.status})`);
  return response.json() as Promise<ClusterResult>;
}

async function writeApi<T>(url: string, body: unknown): Promise<T> {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(record(payload).detail ? text(record(payload).detail) : `API request failed (${response.status})`);
  return payload as T;
}

export function createDataset(body: { name: string; project: string; target_ref: string; description?: string; cases: Record<string, unknown>[] }) { return writeApi<{ id: string; name: string; version: number; cases: number }>("/api/datasets", body); }
export function createJudge(body: { name?: string; project: string; provider: string; model: string; rubric?: string; catalog_id?: string; version?: string }) { return writeApi<{ id: string; name: string; version: string }>("/api/judges", body); }
export async function removeJudge(judgeId: string) { const response = await fetch(`/api/judges/${encodeURIComponent(judgeId)}`, { method: "DELETE" }); const payload = await response.json().catch(() => ({})); if (!response.ok) throw new Error(text(record(payload).detail, `Could not remove judge (${response.status})`)); return payload as { id: string; name: string; status: "archived" }; }
export function createEvaluationRun(body: { project: string; dataset_id: string; judge_ids: string[]; target_ref?: string; suite_name?: string; run_name?: string; concurrency: number }) { return writeApi<{ run_id: string; pid: number; suite_id: string }>("/api/eval-runs", body); }
export function createTraceCluster(body: ClusterRunOptions) { return writeApi<ClusterResult>("/api/trace-clusters", body); }
