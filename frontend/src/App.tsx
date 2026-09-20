import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { createDataset, createEvaluationRun, createJudge, createTraceCluster, loadDatabase, loadJudgeCatalog, loadRunComparison, loadTrace, loadTraceClusters, loadTraceDiff, removeJudge, setEvaluationBaseline } from "./liveAdapter";
import DatasetEditor from "./DatasetEditor";
import Clusters from "./ClusterView";
import RunComparisonView from "./RunComparisonView";
import TraceDiffView from "./TraceDiffView";
import TracePicker from "./TracePicker";
import type { ClusterResult, ClusterRunOptions, Dataset, EvaluationCase, EvaluationRun, Judge, JudgeCatalog, Project, RunComparison, Span, Status, Trace, TraceDiff } from "./types";

type View = "home" | "observability" | "trace" | "waterfall" | "span" | "clusters" | "evaluations" | "run-comparison" | "trace-diff" | "library";
type Modal = "configure" | "run" | "capture" | null;
type LibraryTab = "datasets" | "judges";
type EvaluationDraft = { datasetId: string; judgeIds: string[]; name: string; concurrency: number };
const fmt = (ms: number) => ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`;
const short = (value: string) => value.length > 15 ? `${value.slice(0, 7)}…${value.slice(-5)}` : value;
const statusName = (status: Status) => ["ok", "success"].includes(status) ? "OK" : status === "running" ? "LIVE" : status === "error" ? "ERROR" : status.toUpperCase();
const tracePageSize = 10;

function StatusMark({ status }: { status: Status }) { return <span className={`status ${status}`}><i />{statusName(status)}</span>; }
function Button({ children, onClick, hot, primary = false, active = false, disabled = false, type = "button" }: { children: React.ReactNode; onClick?: () => void; hot?: string; primary?: boolean; active?: boolean; disabled?: boolean; type?: "button" | "submit" }) { return <button type={type} className={`dither-button ${primary ? "primary" : ""} ${active ? "active" : ""}`} aria-current={active ? "page" : undefined} onClick={onClick} disabled={disabled}>{children}{hot && <kbd>{hot}</kbd>}</button>; }
function Panel({ title, children, className = "", panelRef, tabIndex }: { title: string; children: React.ReactNode; className?: string; panelRef?: React.RefObject<HTMLElement | null>; tabIndex?: number }) { return <section ref={panelRef} tabIndex={tabIndex} className={`panel ${className}`}><h2>{title}</h2>{children}</section>; }
function Metric({ label, value, note }: { label: string; value: string; note: string }) { return <div className="metric"><span>{label}</span><strong>{value}</strong><small>{note}</small></div>; }

function Wordmark() { const letters = ["E", "V", "A", "L", "O", "N"]; return <div className="wordmark" aria-label="Evalon"><div>{letters.map((letter, index) => <span key={letter} style={{ "--n": index } as React.CSSProperties}>{letter}</span>)}</div><small>agent observability</small></div>; }
function Json({ value }: { value: unknown }) { return <pre>{JSON.stringify(value, null, 2)}</pre>; }

export default function App() {
  const [data, setData] = useState<{ projects: Project[]; traces: Trace[]; runs: EvaluationRun[]; datasets: Dataset[]; judges: Judge[] }>({ projects: [], traces: [], runs: [], datasets: [], judges: [] });
  const [judgeCatalog, setJudgeCatalog] = useState<JudgeCatalog>({ entries: [], packs: [] });
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const adapter = useMemo(() => ({ projects: () => data.projects, traces: (id: string) => data.traces.filter(item => item.project === id), runs: () => data.runs, datasets: () => data.datasets, judges: () => data.judges }), [data]);
  const [view, setView] = useState<View>("observability");
  const [project, setProject] = useState("");
  const [traceId, setTraceId] = useState("");
  const [spanId, setSpanId] = useState("");
  const [runId, setRunId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [judgeId, setJudgeId] = useState("");
  const [libraryTab, setLibraryTab] = useState<LibraryTab>("datasets");
  const [evaluationDraft, setEvaluationDraft] = useState<EvaluationDraft>({ datasetId: "", judgeIds: [], name: "", concurrency: 1 });
  const [evaluationStep, setEvaluationStep] = useState<1 | 2 | 3>(1);
  const [returnToEvaluation, setReturnToEvaluation] = useState(false);
  const [tab, setTab] = useState<"io" | "metadata" | "raw">("io");
  const [spanFocus, setSpanFocus] = useState<"input" | "output" | null>(null);
  const [query, setQuery] = useState("");
  const [tracePage, setTracePage] = useState(0);
  const [live, setLive] = useState(true);
  const [modal, setModal] = useState<Modal>(null);
  const [toast, setToast] = useState("");
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [clusterResult, setClusterResult] = useState<ClusterResult | null>(null);
  const [clusterLoading, setClusterLoading] = useState(false);
  const [clusterRunning, setClusterRunning] = useState(false);
  const [clusterError, setClusterError] = useState("");
  const [comparison, setComparison] = useState<RunComparison | null>(null);
  const [comparisonLoading, setComparisonLoading] = useState(false);
  const [comparisonError, setComparisonError] = useState("");
  const [comparisonCase, setComparisonCase] = useState<EvaluationCase | null>(null);
  const [baselineTraceId, setBaselineTraceId] = useState("");
  const [candidateTraceId, setCandidateTraceId] = useState("");
  const [traceDiff, setTraceDiff] = useState<TraceDiff | null>(null);
  const [traceDiffLoading, setTraceDiffLoading] = useState(false);
  const [traceDiffError, setTraceDiffError] = useState("");
  const traceDiffRequestRef = useRef(0);
  const launcherRef = useRef<HTMLElement | null>(null);
  const viewHistoryRef = useRef<View[]>([]);
  const reload = async () => {
    setLoading(true);
    setLoadError("");
    try {
      const [next, catalog] = await Promise.all([loadDatabase(), loadJudgeCatalog()]);
      setData(next);
      setJudgeCatalog(catalog);
      setRuns(next.runs);
      setProject(current => current || next.projects[0]?.id || "");
      setTraceId(current => current || next.traces[0]?.id || "");
      setSpanId(current => current || next.traces[0]?.spans[0]?.id || "");
      setRunId(current => current || next.runs[0]?.id || "");
      setDatasetId(current => current || next.datasets[0]?.id || "");
      setJudgeId(current => current || next.judges[0]?.id || "");
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : "Could not load the local database");
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => { void reload(); }, []);
  const refreshClusters = async (scopeProject: string, allStatuses = false, status = "error") => {
    setClusterLoading(true);
    setClusterError("");
    try {
      setClusterResult(await loadTraceClusters(scopeProject, allStatuses, status));
    } catch (error) {
      setClusterError(error instanceof Error ? error.message : "Could not load trace clusters");
    } finally {
      setClusterLoading(false);
    }
  };
  useEffect(() => { if (project) void refreshClusters(project); }, [project]);
  const traces = adapter.traces(project);
  const trace = traces.find(item => item.id === traceId) ?? traces[0];
  const span = trace?.spans.find(item => item.id === spanId) ?? trace?.spans[0] ?? { id: "", name: "no spans recorded", kind: "custom" as const, offset: 0, duration: 0, status: "pending" as const, input: null, output: null, metadata: {} };
  const selectedProject = adapter.projects().find(item => item.id === project) ?? adapter.projects()[0];
  const projectRuns = runs.filter(item => item.project === project);
  const projectDatasets = adapter.datasets().filter(item => item.project === project);
  const projectJudges = adapter.judges().filter(item => item.project === project || item.project === "—");
  const selectedRun = projectRuns.find(item => item.id === runId) ?? projectRuns[0];
  const selectedBaselineRunId = selectedRun?.baselineRunId || selectedRun?.suiteBaselineRunId || "";
  const dataset = projectDatasets.find(item => item.id === datasetId) ?? projectDatasets[0];
  const judge = projectJudges.find(item => item.id === judgeId) ?? projectJudges[0];
  const filtered = useMemo(() => traces.filter(item => `${item.name} ${item.id} ${item.session} ${item.status}`.toLowerCase().includes(query.toLowerCase())), [traces, query]);
  const tracePageCount = Math.max(1, Math.ceil(filtered.length / tracePageSize));
  const currentTracePage = Math.min(tracePage, tracePageCount - 1);
  const visibleTraces = filtered.slice(currentTracePage * tracePageSize, (currentTracePage + 1) * tracePageSize);
  const go = (next: View) => {
    if (next === view) return;
    viewHistoryRef.current.push(view);
    setView(next);
    setQuery("");
  };
  const goBack = () => {
    const previous = viewHistoryRef.current.pop();
    if (previous) setView(previous);
    else if (view !== "home") setView("home");
    setQuery("");
  };
  const note = (message: string) => { setToast(message); window.setTimeout(() => setToast(""), 4200); };
  const chooseTrace = (item: Trace) => { setTraceId(item.id); setSpanId(item.spans[0]?.id ?? ""); };
  const chooseProject = (id: string) => {
    setProject(id);
    setTracePage(0);
    const firstTrace = adapter.traces(id)[0];
    if (firstTrace) chooseTrace(firstTrace);
    setDatasetId(adapter.datasets().find(item => item.project === id)?.id ?? "");
    setJudgeId(adapter.judges().find(item => item.project === id || item.project === "—")?.id ?? "");
    setRunId(runs.find(item => item.project === id)?.id ?? "");
    setEvaluationDraft({ datasetId: adapter.datasets().find(item => item.project === id)?.id ?? "", judgeIds: [], name: "", concurrency: 1 });
  };
  const refresh = () => { reload(); note("Refreshed from the local SQLite database."); };
  const compareBaseline = async () => {
    if (!selectedRun) { note("Choose an evaluation run to compare."); return; }
    const baselineId = selectedRun.baselineRunId || selectedRun.suiteBaselineRunId;
    if (baselineId === selectedRun.id) { note("This evaluation is the configured baseline. Choose a candidate evaluation to compare against it."); return; }
    setComparisonLoading(true);
    setComparisonError("");
    setComparison(null);
    try {
      const result = await loadRunComparison(selectedRun.id);
      setComparison(result);
      setComparisonCase(result.cases.find(item => item.change !== "unchanged") ?? result.cases[0] ?? null);
      go("run-comparison");
    } catch (error) {
      setComparisonError(error instanceof Error ? error.message : "Could not compare evaluation runs");
      go("run-comparison");
    } finally {
      setComparisonLoading(false);
    }
  };
  const openTrace = async (id: string, nextView: View = "trace") => {
    try {
      let selected = data.traces.find(item => item.id === id);
      if (!selected) {
        selected = await loadTrace(id);
        setData(current => current.traces.some(item => item.id === selected!.id) ? current : { ...current, traces: [...current.traces, selected as Trace] });
      }
      setTraceId(selected.id);
      setSpanId(selected.spans[0]?.id ?? "");
      go(nextView);
    } catch (error) { note(error instanceof Error ? error.message : "Could not open the trace"); }
  };
  const compareTraces = async (baselineId = baselineTraceId, candidateId = candidateTraceId) => {
    const requestId = ++traceDiffRequestRef.current;
    if (!baselineId || !candidateId) { setTraceDiffLoading(false); setTraceDiff(null); setTraceDiffError("Choose both a baseline and candidate trace."); return; }
    if (baselineId === candidateId) { setTraceDiffLoading(false); setTraceDiff(null); setTraceDiffError("Choose two different traces to compare."); return; }
    setBaselineTraceId(baselineId);
    setCandidateTraceId(candidateId);
    setTraceDiffLoading(true);
    setTraceDiffError("");
    setTraceDiff(null);
    try {
      const result = await loadTraceDiff(baselineId, candidateId);
      if (traceDiffRequestRef.current === requestId) setTraceDiff(result);
    } catch (error) {
      if (traceDiffRequestRef.current === requestId) setTraceDiffError(error instanceof Error ? error.message : "Could not compare traces");
    } finally {
      if (traceDiffRequestRef.current === requestId) setTraceDiffLoading(false);
    }
  };
  const openTraceDiff = (baselineId: string, candidateId: string, caseId = "") => {
    setComparisonCase(current => current?.caseId === caseId ? current : comparison?.cases.find(item => item.caseId === caseId) ?? null);
    setBaselineTraceId(baselineId);
    setCandidateTraceId(candidateId);
    go("trace-diff");
    void compareTraces(baselineId, candidateId);
  };
  const closeModal = () => setModal(null);
  const openModal = (next: Modal) => { if (next === null) { closeModal(); return; } launcherRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null; setModal(next); };
  const openEvaluation = (next: Partial<EvaluationDraft> = {}, step: 1 | 2 | 3 = 1) => {
    setEvaluationDraft(current => {
      const requestedDatasetId = next.datasetId ?? current.datasetId;
      const requestedJudgeIds = next.judgeIds ?? current.judgeIds;
      const validJudgeIds = requestedJudgeIds.filter(id => projectJudges.some(item => item.id === id));
      return {
        ...current,
        datasetId: projectDatasets.some(item => item.id === requestedDatasetId) ? requestedDatasetId : projectDatasets[0]?.id ?? "",
        judgeIds: validJudgeIds.length ? validJudgeIds : projectJudges.length === 1 ? [projectJudges[0].id] : [],
        name: next.name ?? current.name,
        concurrency: next.concurrency ?? current.concurrency,
      };
    });
    setEvaluationStep(step);
    openModal("run");
  };

  useEffect(() => {
    if (!selectedProject || !trace) return;
    const handler = (event: globalThis.KeyboardEvent) => {
      const target = event.target as HTMLElement;
      const key = event.key.toLowerCase();
      if (modal) { if (key === "escape") { event.preventDefault(); closeModal(); } return; }
      if (target.matches("input, textarea, select") || event.metaKey || event.ctrlKey || event.altKey) return;
      if (key === "escape") { if (view !== "home") goBack(); return; }
      if (key === "r") refresh();
      if (key === " ") { event.preventDefault(); setLive(value => !value); }
      if (key === "arrowup" || key === "arrowdown") {
        const direction = key === "arrowup" ? -1 : 1;
        const move = <T extends { id: string }>(items: T[], currentId: string, select: (item: T) => void) => {
          if (!items.length) return false;
          const current = items.findIndex(item => item.id === currentId);
          const next = Math.min(items.length - 1, Math.max(0, (current < 0 ? 0 : current) + direction));
          select(items[next]);
          return true;
        };
        const handled = view === "home" ? move(adapter.projects(), project, item => chooseProject(item.id))
          : view === "observability" ? move(visibleTraces, trace.id, chooseTrace)
          : view === "trace" ? move(trace.spans, span.id, item => setSpanId(item.id))
          : view === "evaluations" ? move(projectRuns, runId, item => setRunId(item.id))
          : view === "library" && libraryTab === "datasets" ? move(projectDatasets, datasetId, item => setDatasetId(item.id))
          : view === "library" && libraryTab === "judges" ? move(projectJudges, judgeId, item => setJudgeId(item.id))
          : false;
        if (handled) event.preventDefault();
      }
      if (key === "enter") {
        if (view === "home") go("observability");
        else if (view === "observability") go("trace");
        else if (view === "trace") go("span");
      }
      if (key === "/" && view === "observability") { event.preventDefault(); document.getElementById("trace-search")?.focus(); }
      if (key === "o") go("observability"); if (key === "e") go("evaluations"); if (key === "l") go("library");
      if (key === "k") go("clusters");
      if (key === "w" && view === "trace") go("waterfall"); if (key === "c" && view === "library" && libraryTab === "judges") openModal("configure");
      if (key === "1" && view === "span") { setTab("io"); setSpanFocus("input"); } if (key === "2" && view === "span") { setTab("io"); setSpanFocus("output"); } if (key === "3" && view === "span") { setTab("metadata"); setSpanFocus(null); } if (key === "4" && view === "span") { setTab("raw"); setSpanFocus(null); }
      if (key === "u" && ["evaluations", "library"].includes(view)) openEvaluation(); if (key === "x" && view === "evaluations") cancelRun(); if (key === "b" && view === "evaluations") void compareBaseline(); if (key === "m" && view === "evaluations") void markBaseline(); if (key === "n" && view === "evaluations") rerun(); if (key === "t" && view === "evaluations" && selectedRun?.candidateTrace) void openTrace(selectedRun.candidateTrace); if (key === "g" && view === "evaluations" && selectedRun?.judgeTrace) void openTrace(selectedRun.judgeTrace); if (key === "d" && view === "trace") { setBaselineTraceId(trace.id); setCandidateTraceId(""); setTraceDiff(null); setTraceDiffError(""); go("trace-diff"); } if (key === "s" && view === "trace-diff" && baselineTraceId && candidateTraceId) { const nextBaseline = candidateTraceId; setBaselineTraceId(candidateTraceId); setCandidateTraceId(baselineTraceId); void compareTraces(nextBaseline, baselineTraceId); }
    };
    window.addEventListener("keydown", handler); return () => window.removeEventListener("keydown", handler);
  });
  function cancelRun() { note("The browser is read-only. Cancel the run with the Evalon CLI."); }
  async function markBaseline() {
    if (!selectedRun) return;
    try {
      const result = await setEvaluationBaseline(selectedRun.id);
      await reload();
      note(`${short(result.runId)} is now the comparison baseline.`);
    } catch (error) { note(error instanceof Error ? error.message : "Could not set the comparison baseline."); }
  }
  function rerun() { note("The browser is read-only. Start evaluation runs with the Evalon CLI."); }
  const removeSelectedJudge = async () => {
    if (!judge) return;
    if (!window.confirm(`Remove pass criterion \"${judge.name}\"? Past evaluations will keep their history.`)) return;
    try {
      const removed = await removeJudge(judge.id);
      await reload();
      setJudgeId("");
      setEvaluationDraft(current => ({ ...current, judgeIds: current.judgeIds.filter(id => id !== removed.id) }));
      note(`${removed.name} removed from future evaluation runs.`);
    } catch (error) {
      note(error instanceof Error ? error.message : "Could not remove the pass criterion.");
    }
  };
  const runClusters = async (options: ClusterRunOptions) => {
    setClusterRunning(true);
    setClusterError("");
    try {
      const result = await createTraceCluster(options);
      setClusterResult(result);
      note(`Clustered ${result.trace_count} traces into ${result.cluster_count} groups.`);
    } catch (error) {
      setClusterError(error instanceof Error ? error.message : "The cluster run failed");
    } finally {
      setClusterRunning(false);
    }
  };
  const openClusterTrace = async (id: string) => { await openTrace(id); };

  if (loading) return <main className="app-shell"><p className="empty">loading local SQLite data…</p></main>;
  if (loadError) return <main className="app-shell"><p className="empty">{loadError}. Start the API with <code>uv run python -m evalon.web</code>, then try again.</p><Button primary onClick={reload}>TRY AGAIN</Button></main>;
  if (!selectedProject || !trace) return <main className="app-shell"><p className="empty">No traces exist in this database yet. Record a trace, then press refresh.</p><Button primary onClick={reload}>REFRESH</Button></main>;

  return <main className="app-shell">
    <header><button type="button" className="mini-logo" onClick={() => go("home")}>EVALON<span>///</span></button>{view !== "home" && <button type="button" className="back-button" onClick={goBack} aria-label="Go back to the previous page">← BACK</button>}<nav aria-label="Primary navigation"><Button active={["observability", "trace", "waterfall", "span", "clusters"].includes(view)} onClick={() => go("observability")}>OBSERVE <kbd>o</kbd></Button><Button active={view === "evaluations"} onClick={() => go("evaluations")}>EVALUATIONS <kbd>e</kbd></Button><Button active={view === "library"} onClick={() => go("library")}>LIBRARY <kbd>l</kbd></Button></nav></header>
    {view === "home" && <Home projects={adapter.projects()} project={project} setProject={chooseProject} open={() => go("observability")} refresh={refresh} />}
    {view === "observability" && <Observability project={selectedProject.name} traces={visibleTraces} trace={trace} query={query} setQuery={value => { setQuery(value); setTracePage(0); }} chooseTrace={chooseTrace} open={() => go("trace")} clusters={() => go("clusters")} live={live} setLive={setLive} refresh={refresh} page={currentTracePage} pageCount={tracePageCount} total={filtered.length} setPage={setTracePage} />}
    {view === "trace" && <TraceDetail trace={trace} span={span} setSpanId={setSpanId} openSpan={() => go("span")} waterfall={() => go("waterfall")} back={goBack} refresh={refresh} addToDataset={() => openModal("capture")} compareTrace={() => { setBaselineTraceId(trace.id); setCandidateTraceId(""); setTraceDiff(null); setTraceDiffError(""); go("trace-diff"); }} />}
    {view === "waterfall" && <Waterfall trace={trace} back={goBack} />}
    {view === "span" && <SpanDetail trace={trace} span={span} tab={tab} setTab={setTab} focusPane={spanFocus} clearFocusPane={() => setSpanFocus(null)} back={goBack} />}
    {view === "clusters" && <Clusters key={project} project={project} result={clusterResult} loading={clusterLoading} running={clusterRunning} error={clusterError} load={(allStatuses, status) => refreshClusters(project, allStatuses, status)} run={runClusters} openTrace={openClusterTrace} />}
    {view === "evaluations" && <Evaluations runs={projectRuns} run={selectedRun} runId={runId} setRunId={setRunId} baseline={selectedBaselineRunId} start={() => openEvaluation()} cancel={cancelRun} rerun={rerun} mark={markBaseline} compare={compareBaseline} candidate={() => { if (selectedRun?.candidateTrace) void openTrace(selectedRun.candidateTrace); }} judgeTrace={() => { if (selectedRun?.judgeTrace) void openTrace(selectedRun.judgeTrace); }} />}
    {view === "run-comparison" && <RunComparisonView comparison={comparison} loading={comparisonLoading} error={comparisonError} onSelectCase={setComparisonCase} onOpenTrace={id => { void openTrace(id); }} onOpenTraceDiff={openTraceDiff} />}
    {view === "trace-diff" && <section className="comparison-view"><div className="comparison-header"><div><p>TRACE DIFF</p><h1>{comparisonCase ? `Case ${comparisonCase.caseId}` : "Compare two executions"}</h1><small>Align spans and inspect the changed inputs, outputs, metadata, timing, and errors.</small></div><Button onClick={goBack}>BACK</Button></div><TracePicker traces={traces} baselineTraceId={baselineTraceId} candidateTraceId={candidateTraceId} onBaselineTraceChange={setBaselineTraceId} onCandidateTraceChange={setCandidateTraceId} onCompare={(nextBaseline, nextCandidate) => { void compareTraces(nextBaseline, nextCandidate); }} disabled={traceDiffLoading} />{traceDiffError && <p className="comparison-error">{traceDiffError}</p>}<TraceDiffView diff={traceDiff} loading={traceDiffLoading} error="" onOpenTrace={id => { void openTrace(id); }} onSwap={() => { const nextBaseline = candidateTraceId; setBaselineTraceId(candidateTraceId); setCandidateTraceId(baselineTraceId); void compareTraces(nextBaseline, baselineTraceId); }} onBack={goBack} /></section>}
    {view === "library" && <><LibraryHeader tab={libraryTab} setTab={setLibraryTab} />{libraryTab === "datasets" ? <Datasets datasets={projectDatasets} dataset={dataset} datasetId={datasetId} setDatasetId={setDatasetId} project={project} save={async value => { const created = await createDataset({ ...value, project }); await reload(); setDatasetId(created.id); setEvaluationDraft(current => ({ ...current, datasetId: created.id })); note(`${created.name} saved and ready to evaluate.`); if (returnToEvaluation) { setReturnToEvaluation(false); go("evaluations"); openModal("run"); } }} run={() => openEvaluation({ datasetId: dataset?.id ?? "" }, 2)} /> : <Judges judges={projectJudges} judge={judge} judgeId={judgeId} setJudgeId={setJudgeId} configure={() => openModal("configure")} run={() => openEvaluation({ judgeIds: judge ? [judge.id] : [] }, 1)} remove={removeSelectedJudge} />}</>}
    {toast && <aside className="toast" role="status">{toast}</aside>}
    {modal === "configure" && <Configure close={() => { if (returnToEvaluation) { setReturnToEvaluation(false); setModal("run"); } else closeModal(); }} launcher={launcherRef.current} project={project} catalog={judgeCatalog} saved={async created => { await reload(); const createdIds = created.map(item => item.id); setJudgeId(createdIds.at(-1) ?? ""); note(`${created.length} ${created.length === 1 ? "criterion is" : "criteria are"} ready to use.`); if (returnToEvaluation) { setEvaluationDraft(current => ({ ...current, judgeIds: [...new Set([...current.judgeIds, ...createdIds])] })); setReturnToEvaluation(false); openModal("run"); } }} />}
    {modal === "run" && <RunDialog close={closeModal} launcher={launcherRef.current} project={project} datasets={projectDatasets} judges={projectJudges} draft={evaluationDraft} setDraft={setEvaluationDraft} step={evaluationStep} setStep={setEvaluationStep} manageDatasets={() => { setReturnToEvaluation(true); closeModal(); setLibraryTab("datasets"); go("library"); }} addCriteria={() => { setReturnToEvaluation(true); setModal("configure"); }} started={async run => { closeModal(); await reload(); setRunId(run.run_id); go("evaluations"); setEvaluationStep(1); setEvaluationDraft(current => ({ ...current, name: "" })); note(`Evaluation ${short(run.run_id)} started.`); }} />}
    {modal === "capture" && <Capture close={closeModal} launcher={launcherRef.current} notify={note} trace={trace} catalog={judgeCatalog} />}
  </main>;
}

function Home({ projects, project, setProject, open, refresh }: { projects: Project[]; project: string; setProject: (value: string) => void; open: () => void; refresh: () => void }) { const p = projects.find(item => item.id === project) ?? projects[0]; return <><Wordmark /><div className="metrics"><Metric label="selected project" value={p.name} note="current scope" /><Metric label="activity" value={p.traces.toLocaleString()} note="traces recorded" /><Metric label="reliability" value={`${(100 - p.errors / p.traces * 100).toFixed(1)}%`} note={`${p.errors} errors`} /><Metric label="latency" value={p.latency} note="p50 duration" /><Metric label="usage" value={p.cost} note="estimated cost" /></div><Panel title="PROJECT INDEX"><div className="table-wrap"><table><thead><tr><th>PROJECT</th><th>STATUS</th><th>TRACES</th><th>ERRORS</th><th>LATENCY</th><th>COST</th></tr></thead><tbody>{projects.map(item => <tr key={item.id} className={item.id === project ? "selected" : ""} onClick={() => setProject(item.id)} onDoubleClick={open} tabIndex={0}><td><b>{item.name}</b><small>{item.id}</small></td><td><StatusMark status={item.status} /></td><td>{item.traces.toLocaleString()}</td><td>{item.errors}</td><td>{item.latency}</td><td>{item.cost}</td></tr>)}</tbody></table></div></Panel><Actions><Button primary onClick={open}>OPEN <kbd>enter</kbd></Button><Button onClick={refresh}>REFRESH <kbd>r</kbd></Button></Actions></>; }
function Observability({ project, traces, trace, query, setQuery, chooseTrace, open, clusters, live, setLive, refresh, page, pageCount, total, setPage }: { project: string; traces: Trace[]; trace: Trace; query: string; setQuery: (value: string) => void; chooseTrace: (trace: Trace) => void; open: () => void; clusters: () => void; live: boolean; setLive: (value: boolean) => void; refresh: () => void; page: number; pageCount: number; total: number; setPage: (page: number) => void }) { const first = total ? page * tracePageSize + 1 : 0; const last = Math.min((page + 1) * tracePageSize, total); return <><div className="metrics"><Metric label="selected trace" value={short(trace.id)} note={trace.name} /><Metric label="timing" value={fmt(trace.duration)} note="end to end" /><Metric label="activity" value={`${trace.spans.length} spans`} note="captured operations" /><Metric label="agent work" value={trace.model} note="active model" /><Metric label="usage" value={trace.cost} note="estimated cost" /></div><div className="toolbar"><input id="trace-search" value={query} onChange={event => setQuery(event.target.value)} placeholder="Filter trace, id, session, or status" /><span>PROJECT // <b>{project}</b></span></div><div className="split observability-split"><Panel title="RECENT TRACES" className="wide"><div className="table-wrap"><table><thead><tr><th>TRACE</th><th>SESSION</th><th>STARTED</th><th>DURATION</th><th>STATUS</th></tr></thead><tbody>{traces.map(item => <tr key={item.id} className={item.id === trace.id ? "selected" : ""} onClick={() => chooseTrace(item)} onDoubleClick={open} tabIndex={0}><td><b>{item.name}</b><small>{short(item.id)}</small></td><td>{short(item.session)}</td><td>{item.started}</td><td>{fmt(item.duration)}</td><td><StatusMark status={item.status} /></td></tr>)}</tbody></table>{!traces.length && <p className="empty">no matching traces</p>}</div>{total > 0 && <div className="trace-pagination"><span>{first}–{last} OF {total}</span><Button onClick={() => setPage(page - 1)} disabled={page === 0}>PREVIOUS</Button><span>PAGE {page + 1} / {pageCount}</span><Button onClick={() => setPage(page + 1)} disabled={page + 1 === pageCount}>NEXT</Button></div>}</Panel><Panel title="TRACE INSPECTOR" className="inspector"><div className="trace-meta"><b>{trace.name}</b><StatusMark status={trace.status} /><p>{short(trace.id)} · session {short(trace.session)}</p><div><span>DURATION <b>{fmt(trace.duration)}</b></span><span>MODEL <b>{trace.model}</b></span><span>COST <b>{trace.cost}</b></span></div></div><h3>EVENT STREAM</h3><ol className="events" tabIndex={0} aria-label="Trace event stream">{trace.events.map(event => <li key={event}>{event}</li>)}</ol></Panel></div><Actions><Button primary onClick={open}>OPEN TRACE <kbd>enter</kbd></Button><Button onClick={clusters}>FAILURE CLUSTERS <kbd>k</kbd></Button><Button onClick={refresh}>REFRESH <kbd>r</kbd></Button><Button onClick={() => setLive(!live)}>{live ? "LIVE" : "PAUSED"} <kbd>space</kbd></Button></Actions></>; }
function TraceDetail({ trace, span, setSpanId, openSpan, waterfall, back, refresh, addToDataset, compareTrace }: { trace: Trace; span: Span; setSpanId: (value: string) => void; openSpan: () => void; waterfall: () => void; back: () => void; refresh: () => void; addToDataset: () => void; compareTrace: () => void }) { return <><TraceHeading label="TRACE" trace={trace} /><div className="trace-card"><b>{trace.name}</b><StatusMark status={trace.status} /><p>{short(trace.id)} · session {short(trace.session)} · {trace.started}</p><div><span>DURATION <b>{fmt(trace.duration)}</b></span><span>SPANS <b>{trace.spans.length}</b></span><span>MODEL <b>{trace.model}</b></span><span>OUTPUT <b>{String((trace.output as { answer?: string }).answer ?? "—")}</b></span></div></div><Panel title="EXECUTION FLOW"><div className="table-wrap"><table><thead><tr><th>OPERATION</th><th>KIND</th><th>OFFSET</th><th>DURATION</th><th>STATUS</th><th>REQUEST</th><th>RESULT</th></tr></thead><tbody>{trace.spans.map(item => <tr key={item.id} className={item.id === span.id ? "selected" : ""} onClick={() => setSpanId(item.id)} onDoubleClick={openSpan} tabIndex={0}><td><b>{item.parent ? "↳ " : ""}{item.name}</b></td><td><Kind kind={item.kind} /></td><td>+{(item.offset / 1000).toFixed(3)}s</td><td>{fmt(item.duration)}</td><td><StatusMark status={item.status} /></td><td>{preview(item.input)}</td><td>{preview(item.output)}</td></tr>)}</tbody></table></div></Panel><Actions><Button primary onClick={openSpan}>OPEN SPAN <kbd>enter</kbd></Button><Button onClick={back}>TRACES <kbd>esc</kbd></Button><Button onClick={waterfall}>WATERFALL <kbd>w</kbd></Button><Button onClick={compareTrace}>COMPARE TRACE</Button><Button onClick={addToDataset}>ADD TO DATASET</Button><Button onClick={refresh}>REFRESH <kbd>r</kbd></Button></Actions></>; }
function TraceHeading({ label, trace }: { label: string; trace: Trace }) { return <h1 className="view-title">{label} // <em>{trace.name}</em> <small>{short(trace.id)}</small></h1>; }
function Kind({ kind }: { kind: Span["kind"] }) { return <span className={`kind ${kind}`}>{kind === "llm" ? "◆" : kind === "tool" ? "■" : "●"} {kind.toUpperCase()}</span>; }
function Waterfall({ trace, back }: { trace: Trace; back: () => void }) { const max = Math.max(...trace.spans.map(item => item.offset + item.duration)); return <><TraceHeading label="TRACE WATERFALL" trace={trace} /><div className="trace-card compact"><span>each bar is one span; position is start time</span><b>0 ───────────────────────────────────────── {fmt(max)}</b></div><Panel title="SPAN TIMING"><div className="waterfall">{trace.spans.map(item => <div className="water-row" key={item.id}><span>{short(item.name)}</span><small>+{(item.offset / 1000).toFixed(3)}s</small><div className="track"><i className={item.kind} style={{ left: `${item.offset / max * 100}%`, width: `${Math.max(1, item.duration / max * 100)}%` }} /></div><b>{fmt(item.duration)}</b></div>)}</div><p className="legend">◆ LLM &nbsp; ■ TOOL &nbsp; ● CUSTOM</p></Panel><Actions><Button primary onClick={back}>TRACE DETAIL <kbd>esc</kbd></Button></Actions></>; }
function SpanDetail({ trace, span, tab, setTab, focusPane, clearFocusPane, back }: { trace: Trace; span: Span; tab: "io" | "metadata" | "raw"; setTab: (value: "io" | "metadata" | "raw") => void; focusPane: "input" | "output" | null; clearFocusPane: () => void; back: () => void }) {
  const inputPaneRef = useRef<HTMLElement | null>(null);
  const outputPaneRef = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (!focusPane) return;
    const frame = requestAnimationFrame(() => { (focusPane === "input" ? inputPaneRef : outputPaneRef).current?.focus(); clearFocusPane(); });
    return () => cancelAnimationFrame(frame);
  }, [focusPane, clearFocusPane]);
  return <section className="span-detail-view"><TraceHeading label={`${span.kind.toUpperCase()} SPAN`} trace={{ ...trace, name: span.name, id: span.id }} /><div className="trace-card compact"><StatusMark status={span.status} /><p>{short(span.id)} · trace {short(trace.id)} {span.parent && `· parent ${short(span.parent)}`}</p><span>DURATION <b>{fmt(span.duration)}</b></span></div><Panel title="SPAN DETAIL" className="span-detail-panel"><div className="tabs" role="tablist"><button id="span-tab-io" type="button" role="tab" aria-controls="span-panel-io" aria-selected={tab === "io"} className={tab === "io" ? "active" : ""} onClick={() => setTab("io")}>I/O <kbd>1</kbd></button><button id="span-tab-metadata" type="button" role="tab" aria-controls="span-panel-metadata" aria-selected={tab === "metadata"} className={tab === "metadata" ? "active" : ""} onClick={() => setTab("metadata")}>METADATA / ERROR <kbd>3</kbd></button><button id="span-tab-raw" type="button" role="tab" aria-controls="span-panel-raw" aria-selected={tab === "raw"} className={tab === "raw" ? "active" : ""} onClick={() => setTab("raw")}>RAW <kbd>4</kbd></button></div>{tab === "io" && <div id="span-panel-io" role="tabpanel" aria-labelledby="span-tab-io"><div className="io"><Panel title="INPUT" panelRef={inputPaneRef} tabIndex={-1} className="focus-pane"><Json value={span.input} /></Panel><Panel title="OUTPUT" panelRef={outputPaneRef} tabIndex={-1} className="focus-pane"><Json value={span.output} /></Panel></div></div>}{tab === "metadata" && <div id="span-panel-metadata" role="tabpanel" aria-labelledby="span-tab-metadata"><Json value={{ metadata: span.metadata, error: span.error ?? null }} /></div>}{tab === "raw" && <div id="span-panel-raw" role="tabpanel" aria-labelledby="span-tab-raw"><Json value={{ span, trace_id: trace.id }} /></div>}</Panel><Actions><Button primary onClick={back}>TRACE DETAIL <kbd>esc</kbd></Button></Actions></section>;
}
function Actions({ children }: { children: React.ReactNode }) { return <div className="actions">{children}</div>; }
function Empty({ title }: { title: string }) { return <Panel title="LOCAL SQLITE"><p className="empty">{title}</p></Panel>; }
function Evaluations({ runs, run, runId, setRunId, baseline, start, cancel, rerun, mark, compare, candidate, judgeTrace }: { runs: EvaluationRun[]; run?: EvaluationRun; runId: string; setRunId: (id: string) => void; baseline: string; start: () => void; cancel: () => void; rerun: () => void; mark: () => void; compare: () => void; candidate: () => void; judgeTrace: () => void }) { return <><div className="view-toolbar"><div><h1>EVALUATIONS</h1><small>Test a dataset against clear pass criteria, then inspect what changed.</small></div><Button primary onClick={start}>NEW EVALUATION <kbd>u</kbd></Button></div>{runs.length ? <><Panel title="HISTORY"><div className="table-wrap"><table><thead><tr><th>EVALUATION</th><th>DATASET</th><th>RESULT</th><th>CASES</th><th>STATUS</th><th>CREATED</th></tr></thead><tbody>{runs.map(item => <tr key={item.id} className={item.id === runId ? "selected" : ""} onClick={() => setRunId(item.id)} tabIndex={0}><td><b>{item.suite}</b><small>{short(item.id)}{baseline === item.id ? " · ◆ BASELINE" : ""}</small></td><td>{item.dataset}</td><td>{item.score ? `${(item.score * 100).toFixed(0)}% passed` : "—"}</td><td>{item.passed}/{item.total}</td><td><StatusMark status={item.status} /></td><td>{item.created}</td></tr>)}</tbody></table></div></Panel>{run && <Panel title="SELECTED EVALUATION" className="run-detail"><div><b>{run.suite}</b><StatusMark status={run.status} /><p>{run.dataset} · target {run.target}</p><span>RESULT <strong>{run.score ? `${(run.score * 100).toFixed(0)}% passed` : "running"}</strong></span><span>CASES <strong>{run.passed}/{run.total}</strong></span></div></Panel>}<Actions><Button primary onClick={start}>NEW EVALUATION <kbd>u</kbd></Button><Button onClick={cancel}>CANCEL <kbd>x</kbd></Button><Button onClick={rerun}>RERUN <kbd>n</kbd></Button><Button onClick={mark}>MARK BASELINE <kbd>m</kbd></Button><Button onClick={compare}>COMPARE <kbd>b</kbd></Button><Button onClick={candidate}>CANDIDATE TRACE <kbd>t</kbd></Button><Button onClick={judgeTrace}>PASS CHECK TRACE <kbd>g</kbd></Button></Actions></> : <section className="evaluation-empty"><span>01</span><div><h2>Run your first evaluation</h2><p>Choose the examples you want to test, define what a good answer means, and start the run from one guided flow.</p><Button primary onClick={start}>NEW EVALUATION</Button></div></section>}</>; }
function LibraryHeader({ tab, setTab }: { tab: LibraryTab; setTab: (tab: LibraryTab) => void }) { return <div className="view-toolbar library-header"><div><h1>LIBRARY</h1><small>Manage reusable test data and pass criteria.</small></div><div className="library-tabs" role="tablist"><Button active={tab === "datasets"} onClick={() => setTab("datasets")}>DATASETS</Button><Button active={tab === "judges"} onClick={() => setTab("judges")}>PASS CRITERIA</Button></div></div>; }
function Datasets({ datasets, dataset, datasetId, setDatasetId, project, save, run }: { datasets: Dataset[]; dataset?: Dataset; datasetId: string; setDatasetId: (id: string) => void; project: string; save: (value: { name: string; target_ref: string; description: string; cases: Record<string, unknown>[] }) => Promise<void>; run: () => void }) { return <DatasetEditor datasets={datasets} dataset={dataset} datasetId={datasetId} setDatasetId={setDatasetId} project={project} save={save} run={run} />; }
function Judges({ judges, judge, judgeId, setJudgeId, configure, run, remove }: { judges: Judge[]; judge?: Judge; judgeId: string; setJudgeId: (id: string) => void; configure: () => void; run: () => void; remove: () => void }) { return <><div className="view-toolbar"><div><h1>PASS CRITERIA</h1><small>Reuse a proven preset or write a clear pass condition.</small></div><Button primary onClick={configure}>ADD CRITERIA <kbd>c</kbd></Button></div>{judges.length ? <><Panel title="SAVED CRITERIA"><div className="table-wrap"><table><thead><tr><th>CRITERION</th><th>PROVIDER</th><th>MODEL</th><th>VERSION</th><th>STATUS</th></tr></thead><tbody>{judges.map(item => <tr key={item.id} className={item.id === judgeId ? "selected" : ""} onClick={() => setJudgeId(item.id)} tabIndex={0}><td><b>{item.name}</b><small>{item.id}</small></td><td>{item.provider}</td><td>{item.model}</td><td>{item.version}</td><td><StatusMark status={item.status} /></td></tr>)}</tbody></table></div></Panel>{judge && <Detail label="PASS CONDITION" title={judge.name} content={judge.rubric} facts={[judge.provider, judge.model, `v${judge.version}`]} />}</> : <Empty title="No saved criteria for this project. Add a preset or write your own." />}<Actions><Button onClick={configure}>ADD CRITERIA <kbd>c</kbd></Button><Button disabled={!judge} onClick={remove}>REMOVE</Button><Button primary disabled={!judge} onClick={run}>USE IN NEW EVALUATION <kbd>u</kbd></Button></Actions></>; }
function Detail({ label, title, content, facts, children }: { label: string; title: string; content: string; facts: string[]; children?: React.ReactNode }) { return <Panel title={label} className="detail"><b>{title}</b><p>{content}</p><div>{facts.map(fact => <span key={fact}>{fact}</span>)}</div>{children}</Panel>; }
function ModalShell({ title, children, close, launcher }: { title: string; children: React.ReactNode; close: () => void; launcher: HTMLElement | null }) {
  const dialogRef = useRef<HTMLElement | null>(null);
  useEffect(() => { const frame = requestAnimationFrame(() => { dialogRef.current?.querySelector<HTMLElement>("input:not([type=checkbox]), select, textarea, button:not([disabled])")?.focus(); }); return () => { cancelAnimationFrame(frame); launcher?.focus(); }; }, [launcher]);
  const trapFocus = (event: React.KeyboardEvent<HTMLElement>) => {
    if (event.key === "Escape") { event.preventDefault(); close(); return; }
    if (event.key !== "Tab") return;
    const nodes = [...(dialogRef.current?.querySelectorAll<HTMLElement>("a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1'])") ?? [])];
    if (!nodes.length) { event.preventDefault(); return; }
    const current = nodes.indexOf(document.activeElement as HTMLElement);
    const next = event.shiftKey ? (current <= 0 ? nodes.length - 1 : current - 1) : (current === nodes.length - 1 ? 0 : current + 1);
    event.preventDefault(); nodes[next].focus();
  };
  return <div className="modal-backdrop" role="presentation" onMouseDown={close}><section ref={dialogRef} className="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title" tabIndex={-1} onKeyDown={trapFocus} onMouseDown={event => event.stopPropagation()}><div className="modal-heading"><h1 id="modal-title">{title}</h1><button type="button" className="modal-close" onClick={close} aria-label={`Close ${title}`}>CLOSE <span aria-hidden="true">×</span></button></div>{children}</section></div>;
}

const JUDGE_MODELS = {
  anthropic: "anthropic/claude-sonnet-5",
  openai: "openai/gpt-5.6-luna",
  openrouter: "deepseek/deepseek-v4-flash-0731",
} as const;

type JudgeProvider = keyof typeof JUDGE_MODELS;

function Configure({ close, launcher, project, catalog, saved }: { close: () => void; launcher: HTMLElement | null; project: string; catalog: JudgeCatalog; saved: (judges: { id: string; name: string }[]) => Promise<void> }) {
  const [mode, setMode] = useState<"catalog" | "custom">("catalog");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [selectedPack, setSelectedPack] = useState("");
  const [provider, setProvider] = useState<JudgeProvider>("anthropic");
  const model = JUDGE_MODELS[provider];
  const [rubricOverrides, setRubricOverrides] = useState<Record<string, string>>({});
  const [customName, setCustomName] = useState("");
  const [customRubric, setCustomRubric] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const categories = ["Answer quality", "Grounding", "Agent and tool behavior", "Safety"];
  const toggle = (id: string) => {
    setSelectedPack("");
    setSelectedIds(current => current.includes(id) ? current.filter(item => item !== id) : [...current, id]);
  };
  const applyPack = (packId: string) => {
    const pack = catalog.packs.find(item => item.id === packId);
    if (!pack) return;
    setSelectedPack(pack.id);
    setSelectedIds([...pack.judge_ids]);
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (mode === "catalog" && !selectedIds.length) { setError("Choose at least one criterion or recommended pack."); return; }
    if (mode === "custom" && (!customName.trim() || !customRubric.trim())) { setError("Custom criteria need a name and a clear pass condition."); return; }
    setSaving(true);
    setError("");
    try {
      const created: { id: string; name: string; version: string }[] = [];
      if (mode === "catalog") {
        for (const id of selectedIds) {
          const entry = catalog.entries.find(item => item.id === id);
          if (!entry) throw new Error(`Criterion preset ${id} is unavailable.`);
          created.push(await createJudge({ name: entry.name, project, provider, model, catalog_id: entry.id, rubric: rubricOverrides[id] || entry.rubric || undefined }));
        }
      } else {
        created.push(await createJudge({ name: customName, project, provider, model, rubric: customRubric }));
      }
      close();
      await saved(created);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The pass criterion could not be saved.");
    } finally {
      setSaving(false);
    }
  };
  return <ModalShell title="ADD PASS CRITERIA" close={close} launcher={launcher}><form className="judge-catalog" onSubmit={submit}>
    <div className="catalog-intro"><div><strong>Choose what good looks like</strong><p>Each preset returns pass or fail with a reason and evidence. Choose one criterion or start with a recommended pack.</p></div><button type="button" className="text-button" onClick={() => setMode(mode === "catalog" ? "custom" : "catalog")}>{mode === "catalog" ? "WRITE A CUSTOM CRITERION" : "BACK TO PRESETS"}</button></div>
    {mode === "catalog" ? <>
      <section className="catalog-section"><h2>RECOMMENDED BY AGENT TYPE</h2><div className="pack-grid">{catalog.packs.map(pack => <button key={pack.id} type="button" className={`pack-card ${selectedPack === pack.id ? "selected" : ""}`} onClick={() => applyPack(pack.id)}><b>{pack.name}</b><span>{pack.description}</span><small>{pack.judge_ids.length} criteria · {pack.judge_ids.length} model checks per case</small></button>)}</div></section>
      {categories.map(category => {
        const entries = catalog.entries.filter(item => item.category === category);
        if (!entries.length) return null;
        return <section className="catalog-section" key={category}><h2>{category.toUpperCase()}</h2><div className="judge-card-grid">{entries.map(entry => {
          const selected = selectedIds.includes(entry.id);
          return <article key={entry.id} className={`judge-card ${selected ? "selected" : ""}`}><label><input type="checkbox" checked={selected} onChange={() => toggle(entry.id)} /><span><b>{entry.name}</b><small>{entry.description}</small></span></label><div className="judge-card-meta"><span>{entry.cost_hint}</span><span>{entry.included_context_fields.length} input fields</span></div><details><summary>View pass condition and input</summary><p>{entry.rubric}</p><small>Input: {entry.included_context_fields.join(", ")}</small>{selected && <label>Customize this copy<textarea value={rubricOverrides[entry.id] ?? entry.rubric ?? ""} onChange={event => setRubricOverrides(current => ({ ...current, [entry.id]: event.target.value }))} /></label>}</details></article>;
        })}</div></section>;
      })}
    </> : <section className="custom-judge"><label>Criterion name<input required value={customName} onChange={event => setCustomName(event.target.value)} placeholder="Answer correctness" /></label><label>Pass condition<textarea required value={customRubric} onChange={event => setCustomRubric(event.target.value)} placeholder="Pass only if…" /></label></section>}
    <details className="catalog-runtime"><summary>Model and cost settings</summary><div><label>Provider<select value={provider} onChange={event => setProvider(event.target.value as JudgeProvider)}><option value="anthropic">Anthropic</option><option value="openai">OpenAI</option><option value="openrouter">OpenRouter</option></select></label><label>Model<select value={model} disabled><option value={model}>{model}</option></select></label></div><p>{mode === "catalog" ? selectedIds.length : 1} paid model {mode === "catalog" && selectedIds.length !== 1 ? "checks" : "check"} per dataset case.</p></details>
    {error && <p className="dataset-message error">{error}</p>}<div className="modal-actions sticky-actions"><Button type="button" onClick={close}>CANCEL</Button><span>{mode === "catalog" ? `${selectedIds.length} selected` : "custom criterion"}</span><Button primary disabled={saving} type="submit">{saving ? "SAVING…" : mode === "catalog" ? `ADD ${selectedIds.length || ""} ${selectedIds.length === 1 ? "CRITERION" : "CRITERIA"}` : "SAVE CRITERION"}</Button></div>
  </form></ModalShell>;
}
function RunDialog({ close, launcher, project, datasets, judges, draft, setDraft, step, setStep, manageDatasets, addCriteria, started }: { close: () => void; launcher: HTMLElement | null; project: string; datasets: Dataset[]; judges: Judge[]; draft: EvaluationDraft; setDraft: React.Dispatch<React.SetStateAction<EvaluationDraft>>; step: 1 | 2 | 3; setStep: React.Dispatch<React.SetStateAction<1 | 2 | 3>>; manageDatasets: () => void; addCriteria: () => void; started: (run: { run_id: string; pid: number; suite_id: string }) => Promise<void> }) {
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const selectedDataset = datasets.find(item => item.id === draft.datasetId);
  const selectedJudges = judges.filter(item => draft.judgeIds.includes(item.id));
  const toggleJudge = (id: string) => setDraft(current => ({ ...current, judgeIds: current.judgeIds.includes(id) ? current.judgeIds.filter(item => item !== id) : [...current.judgeIds, id] }));
  const nextStep = () => {
    if (step === 1 && !selectedDataset) { setError("Choose a dataset before continuing."); return; }
    if (step === 2 && !selectedJudges.length) { setError("Choose at least one pass criterion."); return; }
    setError("");
    setStep(current => Math.min(3, current + 1) as 1 | 2 | 3);
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (step < 3) { nextStep(); return; }
    if (!selectedDataset || !selectedJudges.length) { setError("Choose a dataset and at least one pass criterion."); return; }
    setStarting(true);
    setError("");
    try {
      const run = await createEvaluationRun({ project, dataset_id: selectedDataset.id, judge_ids: selectedJudges.map(item => item.id), target_ref: selectedDataset.target, run_name: draft.name || undefined, concurrency: draft.concurrency });
      await started(run);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The evaluation run could not be started.");
    } finally {
      setStarting(false);
    }
  };
  return <ModalShell title="NEW EVALUATION" close={close} launcher={launcher}><form className="evaluation-builder" onSubmit={submit}>
    <ol className="evaluation-steps" aria-label="Evaluation setup progress"><li className={step >= 1 ? "active" : ""}><b>1</b><span>Test data</span></li><li className={step >= 2 ? "active" : ""}><b>2</b><span>Pass criteria</span></li><li className={step >= 3 ? "active" : ""}><b>3</b><span>Review</span></li></ol>
    {step === 1 && <section className="evaluation-step"><div className="step-heading"><span>01</span><div><h2>What should Evalon test?</h2><p>Choose the dataset that contains the examples you want to run.</p></div></div>{datasets.length ? <div className="choice-grid" role="radiogroup" aria-label="Test dataset">{datasets.map(item => <label key={item.id} className={`choice-card ${draft.datasetId === item.id ? "selected" : ""}`}><input type="radio" name="dataset" checked={draft.datasetId === item.id} onChange={() => { setDraft(current => ({ ...current, datasetId: item.id })); setError(""); }} /><span><b>{item.name}</b><small>{item.cases} cases · {item.target}</small><p>{item.description || "No description"}</p></span></label>)}</div> : <p className="builder-empty">You do not have a dataset for this project yet.</p>}<button className="text-button" type="button" onClick={manageDatasets}>{datasets.length ? "Manage or create datasets" : "Create your first dataset"}</button></section>}
    {step === 2 && <section className="evaluation-step"><div className="step-heading"><span>02</span><div><h2>What should count as a pass?</h2><p>Choose one or more clear conditions. Evalon checks every dataset case against them.</p></div></div>{judges.length ? <div className="choice-grid" role="group" aria-label="Pass criteria">{judges.map(item => <label key={item.id} className={`choice-card ${draft.judgeIds.includes(item.id) ? "selected" : ""}`}><input type="checkbox" checked={draft.judgeIds.includes(item.id)} onChange={() => { toggleJudge(item.id); setError(""); }} /><span><b>{item.name}</b><small>{item.provider} · {item.model}</small><p>{item.rubric}</p></span></label>)}</div> : <p className="builder-empty">You do not have any pass criteria for this project yet.</p>}<button className="text-button" type="button" onClick={addCriteria}>{judges.length ? "Add another criterion" : "Add your first criterion"}</button></section>}
    {step === 3 && selectedDataset && <section className="evaluation-step review-step"><div className="step-heading"><span>03</span><div><h2>Ready to evaluate</h2><p>Check the setup once, then start the run.</p></div></div><div className="evaluation-review"><article><small>TEST DATA</small><b>{selectedDataset.name}</b><span>{selectedDataset.cases} cases</span></article><article><small>TARGET</small><b>{selectedDataset.target}</b><span>{project}</span></article><article><small>PASS CRITERIA</small><b>{selectedJudges.length}</b><span>{selectedJudges.map(item => item.name).join(", ")}</span></article><article><small>ESTIMATED MODEL CHECKS</small><b>{selectedDataset.cases * selectedJudges.length}</b><span>{selectedDataset.cases} cases × {selectedJudges.length} criteria</span></article></div><p className="review-sentence">Evalon will run <b>{selectedDataset.cases} cases</b> against <b>{selectedDataset.target}</b> and check each output against <b>{selectedJudges.length} {selectedJudges.length === 1 ? "criterion" : "criteria"}</b>.</p><details className="advanced-options"><summary>Advanced options</summary><div><label>Evaluation name<input value={draft.name} onChange={event => setDraft(current => ({ ...current, name: event.target.value }))} placeholder={`${selectedDataset.name} evaluation`} /></label><label>Concurrency<input type="number" min="1" max="32" value={draft.concurrency} onChange={event => setDraft(current => ({ ...current, concurrency: Number(event.target.value) }))} /></label></div></details></section>}
    {error && <p className="dataset-message error">{error}</p>}<div className="modal-actions sticky-actions"><Button type="button" onClick={step === 1 ? close : () => { setError(""); setStep(current => Math.max(1, current - 1) as 1 | 2 | 3); }}>{step === 1 ? "CANCEL" : "BACK"}</Button><span>{step === 1 ? "Choose test data" : step === 2 ? `${selectedJudges.length} selected` : `${selectedDataset?.cases ?? 0} cases ready`}</span><Button primary disabled={starting} type="submit">{starting ? "STARTING…" : step === 3 ? "START EVALUATION" : "CONTINUE"}</Button></div>
  </form></ModalShell>;
}
function Capture({ close, launcher, notify, trace, catalog }: { close: () => void; launcher: HTMLElement | null; notify: (message: string) => void; trace: Trace; catalog: JudgeCatalog }) {
  const [caseId, setCaseId] = useState("");
  const [selectedEvalIds, setSelectedEvalIds] = useState<string[]>([]);
  const [numericValues, setNumericValues] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const staticEvals = catalog.entries.filter(entry => entry.evaluator_type === "static");
  const toggleEval = (id: string) => setSelectedEvalIds(current => current.includes(id) ? current.filter(item => item !== id) : [...current, id]);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!caseId.trim()) return;
    if (!selectedEvalIds.length) { setError("Choose at least one predefined static eval."); return; }
    for (const entry of staticEvals.filter(item => selectedEvalIds.includes(item.id))) {
      for (const parameter of entry.parameters.filter(item => item.kind === "number" && item.required)) {
        const value = numericValues[`${entry.id}.${parameter.name}`];
        if (value === undefined || value.trim() === "" || !Number.isFinite(Number(value))) {
          setError(`Enter a numeric value for ${entry.name}: ${parameter.name}.`);
          return;
        }
      }
    }
    notify(`Capture preview for ${caseId} validated with ${selectedEvalIds.length} static eval${selectedEvalIds.length === 1 ? "" : "s"}. No case was captured or saved.`);
    close();
  };
  return <ModalShell title="CAPTURE TRACE AS CASE" close={close} launcher={launcher}><form className="capture-form" onSubmit={submit}>
    <p>Validate a redacted capture preview. Nothing will be captured or saved.</p>
    <div className="capture-fields"><label>Dataset name<input required defaultValue="travel-golden" /></label><label>Stable case ID<input required value={caseId} onChange={event => setCaseId(event.target.value)} placeholder="travel-flight-001" /></label></div>
    <label>Case input<textarea defaultValue={JSON.stringify(trace.input, null, 2)} /></label>
    <label>Expected output JSON<textarea placeholder="optional expected output" /></label>
    <label><input type="checkbox" /> Use observed trace output as expected</label>
    <label>Tags<input placeholder="travel, regression" /></label>
    <fieldset className="capture-evals"><legend>PREDEFINED STATIC EVALS</legend><p>Choose the deterministic checks for this case. Numeric checks need a value.</p><div className="static-eval-grid">{staticEvals.map(entry => {
      const selected = selectedEvalIds.includes(entry.id);
      const numericParameters = entry.parameters.filter(parameter => parameter.kind === "number");
      return <article key={entry.id} className={`static-eval-card ${selected ? "selected" : ""}`}><label><input type="checkbox" checked={selected} onChange={() => toggleEval(entry.id)} /><span><b>{entry.name}</b><small>{entry.description}</small></span></label>{selected && numericParameters.map(parameter => {
        const key = `${entry.id}.${parameter.name}`;
        return <label key={key}>{parameter.description || parameter.name}<input type="number" step="any" required={parameter.required} value={numericValues[key] ?? String(parameter.default ?? "")} onChange={event => setNumericValues(current => ({ ...current, [key]: event.target.value }))} /></label>;
      })}</article>;
    })}</div></fieldset>
    {error && <p className="dataset-message error">{error}</p>}
    <div className="modal-actions sticky-actions"><Button type="button" onClick={close}>CANCEL</Button><span>{selectedEvalIds.length} selected</span><Button primary type="submit">VALIDATE PREVIEW</Button></div>
  </form></ModalShell>;
}
function preview(value: unknown) { const string = JSON.stringify(value); return string.length > 35 ? `${string.slice(0, 34)}…` : string; }
