export type Status = "ok" | "success" | "error" | "running" | "pending" | "passed" | "failed" | "execution_error" | "evaluator_error" | "cancelled" | "skipped";
export type SpanKind = "llm" | "tool" | "custom";

export interface Project { id: string; name: string; traces: number; errors: number; latency: string; cost: string; status: Status }
export interface Span { id: string; name: string; kind: SpanKind; offset: number; duration: number; status: Status; parent?: string; input: unknown; output: unknown; metadata: Record<string, string>; error?: string }
export interface Trace { id: string; project: string; name: string; session: string; started: string; duration: number; status: Status; model: string; cost: string; input: unknown; output: unknown; events: string[]; spans: Span[] }
export interface EvaluationRun { id: string; project: string; suite: string; suiteId?: string; dataset: string; score: number; passed: number; total: number; status: Status; created: string; target: string; baselineRunId?: string; suiteBaselineRunId?: string; comparisonBaselineId?: string; comparisonBaselineSource?: string; isBaseline?: boolean; candidateTrace?: string; judgeTrace?: string }
export interface Dataset { id: string; name: string; cases: number; updated: string; project: string; target: string; description: string }
export interface Judge { id: string; name: string; project: string; type: "LLM JUDGE"; status: Status; version: string; provider: string; model: string; rubric: string; description: string; configuration: string }
export interface CatalogParameter { name: string; kind: "string" | "number" | "boolean" | "string_list" | "json" | "choice"; required: boolean; default: unknown; description: string; choices: string[] }
export interface JudgeCatalogEntry { id: string; name: string; evaluator_type: "static" | "llm_judge"; description: string; category: string; cost_hint: string; rubric: string | null; static_type: string | null; included_context_fields: string[]; parameters: CatalogParameter[] }
export interface JudgePack { id: string; name: string; description: string; judge_ids: string[] }
export interface JudgeCatalog { entries: JudgeCatalogEntry[]; packs: JudgePack[] }
export interface ClusterMember { trace_id: string; trace_name: string; trace_status: string; similarity: number; representative: boolean }
export interface TraceCluster { id: string; label: string; representative_trace_id: string; size: number; members: ClusterMember[] }
export interface ClusterResult { run_id: string | null; project: string; status: string | null; model: string | null; similarity_threshold: number | null; neighbors: number | null; trace_count: number; cluster_count: number; noise_count: number; created_at: string | null; clusters: TraceCluster[] }
export interface ClusterRunOptions { project: string; status: string | null; all_statuses: boolean; limit: number; similarity_threshold: number; neighbors: number; min_cluster_size: number }

/** A fully populated evaluation run returned by the browser API. */
export interface EvaluationRunDetail extends EvaluationRun {
  datasetVersionId?: string;
  caseRuns: EvaluationCase[];
  metadata: Record<string, unknown>;
}

export type CaseChange = "improved" | "regressed" | "fixed" | "newly_failing" | "unchanged" | "added" | "removed" | "unknown";

export interface EvaluationCase {
  id: string;
  caseId: string;
  change: CaseChange;
  baselineStatus?: Status;
  candidateStatus?: Status;
  baselineScore?: number | null;
  candidateScore?: number | null;
  baselineOutput?: unknown;
  candidateOutput?: unknown;
  baselineTraceId?: string;
  candidateTraceId?: string;
  baselineJudgeTraceIds: string[];
  candidateJudgeTraceIds: string[];
  evaluatorChanges: EvaluatorChange[];
  input?: unknown;
  metadata: Record<string, unknown>;
}

export interface EvaluatorChange {
  name: string;
  version?: string;
  baselineStatus?: Status;
  candidateStatus?: Status;
  baselineScore?: number | null;
  candidateScore?: number | null;
}

export interface RunComparisonMetrics {
  passRateDelta: number;
  candidateCostDelta: number;
  judgeCostDelta: number;
  judgePassRateDelta: number;
  candidateLatencyDeltaMs: number;
  judgeLatencyDeltaMs: number;
  inputTokenDelta: number;
  outputTokenDelta: number;
}

export interface RunComparison {
  state?: "compared" | "baseline_not_configured" | string;
  baselineSource?: string;
  warnings: { code: string; message: string }[];
  baselineRunId: string;
  candidateRunId: string;
  baselineDatasetVersionId?: string;
  candidateDatasetVersionId?: string;
  datasetVersionsDiffer: boolean;
  metrics: RunComparisonMetrics;
  cases: EvaluationCase[];
}

export type TraceDiffChange = "unchanged" | "changed" | "added" | "removed" | "unknown";

/** One aligned pair in a trace comparison. Empty sides are legitimate additions/removals. */
export interface TraceDiffRow {
  id: string;
  baselineSpan?: Span;
  candidateSpan?: Span;
  change: TraceDiffChange;
  match: "id" | "position" | "name" | "unmatched";
  depth: number;
  changeFields: string[];
  durationDelta: number;
  offsetDelta: number;
  errorChanged: boolean;
  inputChanged: boolean;
  outputChanged: boolean;
  metadataChanged: boolean;
}

export interface TraceDiffSummary {
  baselineDuration: number;
  candidateDuration: number;
  durationDelta: number;
  baselineCost: number;
  candidateCost: number;
  costDelta: number;
  baselineInputTokens: number;
  candidateInputTokens: number;
  inputTokenDelta: number;
  baselineOutputTokens: number;
  candidateOutputTokens: number;
  outputTokenDelta: number;
  baselineSpanCount: number;
  candidateSpanCount: number;
  changedSpanCount: number;
  addedSpanCount: number;
  removedSpanCount: number;
  errorChangeCount: number;
}

export interface TraceDiff {
  state?: "compared" | "baseline_trace_missing" | "candidate_trace_missing" | "both_traces_missing" | string;
  baselineTraceId: string;
  candidateTraceId: string;
  baselineTrace?: Trace;
  candidateTrace?: Trace;
  summary: TraceDiffSummary;
  rows: TraceDiffRow[];
  raw: Record<string, unknown>;
}
