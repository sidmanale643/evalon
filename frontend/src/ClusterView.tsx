import { useEffect, useMemo, useRef, useState } from "react";
import type { ClusterMember, ClusterResult, ClusterRunOptions, Status, TraceCluster } from "./types";

const CLUSTER_COLORS = ["#ff8a2b", "#5cb8ff", "#d18aee", "#38c98b", "#ff5f62", "#e2c14d", "#7d78ff", "#ec63ad", "#86ca3d", "#36c4cf"];
const MAP_W = 1000;
const MAP_H = 560;
const GOLDEN_ANGLE = 2.399963229728653;

const short = (value: string) => (value.length > 15 ? `${value.slice(0, 7)}…${value.slice(-5)}` : value);
const statusName = (status: Status) =>
  ["ok", "success"].includes(status) ? "OK" : status === "running" ? "LIVE" : status === "error" ? "ERROR" : status.toUpperCase();
const pct = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
const colorFor = (index: number) => CLUSTER_COLORS[index % CLUSTER_COLORS.length];
const truncateLabel = (label: string, max = 28) => (label.length > max ? `${label.slice(0, max - 1)}…` : label);

function StatusMark({ status }: { status: Status }) {
  return (
    <span className={`status ${status}`}>
      <i />
      {statusName(status)}
    </span>
  );
}

function Button({
  children,
  onClick,
  primary = false,
  disabled = false,
  type = "button",
  className = "",
}: {
  children: React.ReactNode;
  onClick?: () => void;
  primary?: boolean;
  disabled?: boolean;
  type?: "button" | "submit";
  className?: string;
}) {
  return (
    <button type={type} className={`dither-button ${primary ? "primary" : ""} ${className}`} onClick={onClick} disabled={disabled}>
      {children}
    </button>
  );
}

function Panel({ title, children, className = "" }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={`panel ${className}`}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

function Metric({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{note}</small>
    </div>
  );
}

type ClusterStats = {
  clustered: number;
  coverage: number;
  largest: number;
  average: number;
  topShare: number;
  medianSize: number;
  concentration: number;
  avgSimilarity: number;
  statusCounts: { status: string; count: number }[];
  ranked: { cluster: TraceCluster; index: number; color: string; share: number; avgSim: number }[];
};

function computeStats(result: ClusterResult): ClusterStats {
  const clustered = result.trace_count - result.noise_count;
  const coverage = result.trace_count ? clustered / result.trace_count : 0;
  const sizes = result.clusters.map(item => item.size).sort((a, b) => b - a);
  const largest = sizes[0] ?? 0;
  const average = result.cluster_count ? clustered / result.cluster_count : 0;
  const topShare = result.trace_count ? largest / result.trace_count : 0;
  const medianSize = sizes.length ? sizes[Math.floor(sizes.length / 2)] : 0;
  // Herfindahl-style concentration over clustered traces (0 = even, 1 = one cluster).
  const concentration = clustered
    ? sizes.reduce((sum, size) => sum + (size / clustered) ** 2, 0)
    : 0;
  const allMembers = result.clusters.flatMap(cluster => cluster.members);
  const avgSimilarity = allMembers.length
    ? allMembers.reduce((sum, member) => sum + member.similarity, 0) / allMembers.length
    : 0;
  const statusMap = new Map<string, number>();
  for (const member of allMembers) {
    statusMap.set(member.trace_status, (statusMap.get(member.trace_status) ?? 0) + 1);
  }
  const statusCounts = [...statusMap.entries()]
    .map(([status, count]) => ({ status, count }))
    .sort((a, b) => b.count - a.count);
  const ranked = result.clusters.map((cluster, index) => {
    const sims = cluster.members.map(member => member.similarity);
    const avgSim = sims.length ? sims.reduce((a, b) => a + b, 0) / sims.length : 0;
    return {
      cluster,
      index,
      color: colorFor(index),
      share: result.trace_count ? cluster.size / result.trace_count : 0,
      avgSim,
    };
  });
  return {
    clustered,
    coverage,
    largest,
    average,
    topShare,
    medianSize,
    concentration,
    avgSimilarity,
    statusCounts,
    ranked,
  };
}

function memberStats(cluster: TraceCluster) {
  const sims = cluster.members.map(m => m.similarity).sort((a, b) => a - b);
  const avg = sims.length ? sims.reduce((a, b) => a + b, 0) / sims.length : 0;
  const min = sims[0] ?? 0;
  const max = sims[sims.length - 1] ?? 0;
  const statusMap = new Map<string, number>();
  for (const member of cluster.members) {
    statusMap.set(member.trace_status, (statusMap.get(member.trace_status) ?? 0) + 1);
  }
  // 5-bin similarity histogram from 0.5–1.0 (clustering typically lives high).
  const bins = [0, 0, 0, 0, 0];
  for (const sim of sims) {
    const idx = clamp(Math.floor((sim - 0.5) / 0.1), 0, 4);
    bins[idx] += 1;
  }
  return {
    avg,
    min,
    max,
    statusCounts: [...statusMap.entries()].map(([status, count]) => ({ status, count })).sort((a, b) => b.count - a.count),
    bins,
    sortedMembers: [...cluster.members].sort((a, b) => {
      if (a.representative !== b.representative) return a.representative ? -1 : 1;
      return b.similarity - a.similarity;
    }),
  };
}

type ClusterMapNode = {
  cluster: TraceCluster;
  member: ClusterMember;
  x: number;
  y: number;
  radius: number;
  color: string;
  clusterIndex: number;
};

type ClusterCenter = { id: string; x: number; y: number; color: string; label: string; size: number; index: number };

export default function Clusters({
  project,
  result,
  loading,
  running,
  error,
  load,
  run,
  openTrace,
}: {
  project: string;
  result: ClusterResult | null;
  loading: boolean;
  running: boolean;
  error: string;
  load: (allStatuses: boolean, status: string) => Promise<void>;
  run: (options: ClusterRunOptions) => Promise<void>;
  openTrace: (id: string) => Promise<void>;
}) {
  const [scope, setScope] = useState("error");
  const [limit, setLimit] = useState(500);
  const [similarity, setSimilarity] = useState(0.78);
  const [neighbors, setNeighbors] = useState(5);
  const [minSize, setMinSize] = useState(2);
  const [clusterId, setClusterId] = useState("");
  const [memberFilter, setMemberFilter] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);

  useEffect(() => {
    setClusterId(result?.clusters[0]?.id ?? "");
    setMemberFilter("");
  }, [result?.run_id]);

  // Collapse settings once a run exists; open them when empty.
  useEffect(() => {
    setSettingsOpen(!result?.run_id);
  }, [result?.run_id]);

  const selected = result?.clusters.find(item => item.id === clusterId) ?? result?.clusters[0];
  const stats = useMemo(() => (result ? computeStats(result) : null), [result]);
  const allStatuses = scope === "all";
  const trigger = () =>
    run({
      project,
      status: allStatuses ? null : scope,
      all_statuses: allStatuses,
      limit,
      similarity_threshold: similarity,
      neighbors,
      min_cluster_size: minSize,
    });

  return (
    <section className="cluster-view">
      <div className="view-toolbar">
        <div>
          <h1>TRACE CLUSTERS</h1>
          <small>Find repeated behavior and failure patterns across semantically similar traces.</small>
        </div>
        <div className="cluster-toolbar-actions">
          <Button disabled={loading || running} onClick={() => load(allStatuses, scope)}>
            {loading ? "LOADING…" : "LOAD LATEST"}
          </Button>
          <Button onClick={() => setSettingsOpen(open => !open)} className={settingsOpen ? "active" : ""}>
            {settingsOpen ? "HIDE SETTINGS" : "SETTINGS"}
          </Button>
          <Button primary disabled={running} onClick={trigger}>
            {running ? "CLUSTERING…" : "RUN CLUSTERING"}
          </Button>
        </div>
      </div>

      {settingsOpen && (
        <Panel title="CLUSTER RUN SETTINGS" className="cluster-settings">
          <div className="cluster-controls">
            <label>
              Trace scope
              <select value={scope} onChange={event => setScope(event.target.value)}>
                <option value="error">Errors</option>
                <option value="success">Successful</option>
                <option value="running">Running</option>
                <option value="all">All statuses</option>
              </select>
            </label>
            <label>
              Trace limit
              <input type="number" min={1} max={5000} value={limit} onChange={event => setLimit(Number(event.target.value))} />
            </label>
            <label>
              Similarity
              <input type="number" min={0} max={1} step={0.01} value={similarity} onChange={event => setSimilarity(Number(event.target.value))} />
            </label>
            <label>
              Neighbors
              <input type="number" min={1} max={100} value={neighbors} onChange={event => setNeighbors(Number(event.target.value))} />
            </label>
            <label>
              Minimum size
              <input type="number" min={2} max={500} value={minSize} onChange={event => setMinSize(Number(event.target.value))} />
            </label>
          </div>
          <p className="cluster-settings-note">Embeddings stay local. Existing embeddings are reused when trace content has not changed.</p>
        </Panel>
      )}

      {error && <p className="dataset-message error">{error}</p>}

      {result?.run_id && stats ? (
        <>
          <div className="metrics cluster-metrics">
            <Metric label="traces analyzed" value={result.trace_count.toLocaleString()} note={result.status ?? "all statuses"} />
            <Metric label="clusters" value={result.cluster_count.toLocaleString()} note={`${stats.average.toFixed(1)} avg size`} />
            <Metric label="coverage" value={pct(stats.coverage)} note={`${stats.clustered} grouped · ${result.noise_count} noise`} />
            <Metric label="largest pattern" value={stats.largest.toLocaleString()} note={`${pct(stats.topShare)} of traces`} />
            <Metric label="avg similarity" value={pct(stats.avgSimilarity)} note={`conc. ${pct(stats.concentration)}`} />
          </div>

          <div className="cluster-run-meta">
            <span>
              RUN <b>{short(result.run_id)}</b>
            </span>
            <span>
              CREATED <b>{result.created_at ? new Date(result.created_at).toLocaleString() : "—"}</b>
            </span>
            <span>
              MODEL <b>{result.model ?? "—"}</b>
            </span>
            <span>
              THRESHOLD <b>{result.similarity_threshold?.toFixed(2) ?? "—"}</b>
            </span>
            <span>
              NEIGHBORS <b>{result.neighbors ?? "—"}</b>
            </span>
          </div>

          <div className="cluster-workspace">
            {result.clusters.length ? (
              <ClusterMap
                result={result}
                selectedClusterId={selected?.id ?? ""}
                selectCluster={id => {
                  setClusterId(id);
                  setMemberFilter("");
                }}
                openTrace={openTrace}
              />
            ) : (
              <Panel title="SEMANTIC CLUSTER MAP" className="cluster-map-panel">
                <p className="empty">
                  {result.trace_count === 0
                    ? `No ${result.status ?? "matching"} traces exist in this project. Choose another trace scope.`
                    : "No groups met the current similarity and minimum size settings. Lower the similarity or minimum size, or include more traces."}
                </p>
              </Panel>
            )}

            <ClusterAnalytics
              result={result}
              stats={stats}
              selected={selected}
              selectedIndex={result.clusters.findIndex(c => c.id === selected?.id)}
              selectCluster={id => {
                setClusterId(id);
                setMemberFilter("");
              }}
              openTrace={openTrace}
              memberFilter={memberFilter}
              setMemberFilter={setMemberFilter}
            />
          </div>
        </>
      ) : (
        !loading && (
          <Panel title="NO SAVED CLUSTER RUN">
            <div className="cluster-empty">
              <b>No cluster result exists for {project} and this trace scope.</b>
              <p>Run clustering to group repeated failures, tool patterns, and similar outputs. The first run may download the local embedding model.</p>
            </div>
          </Panel>
        )
      )}
    </section>
  );
}

function ClusterAnalytics({
  result,
  stats,
  selected,
  selectedIndex,
  selectCluster,
  openTrace,
  memberFilter,
  setMemberFilter,
}: {
  result: ClusterResult;
  stats: ClusterStats;
  selected?: TraceCluster;
  selectedIndex: number;
  selectCluster: (id: string) => void;
  openTrace: (id: string) => Promise<void>;
  memberFilter: string;
  setMemberFilter: (value: string) => void;
}) {
  const selectedColor = selectedIndex >= 0 ? colorFor(selectedIndex) : "#ff8a2b";
  const detail = selected ? memberStats(selected) : null;
  const filter = memberFilter.trim().toLowerCase();
  const filteredMembers = detail
    ? detail.sortedMembers.filter(member => {
        if (!filter) return true;
        return (
          member.trace_name.toLowerCase().includes(filter) ||
          member.trace_id.toLowerCase().includes(filter) ||
          member.trace_status.toLowerCase().includes(filter)
        );
      })
    : [];
  const maxBin = detail ? Math.max(1, ...detail.bins) : 1;
  const maxRankSize = Math.max(1, stats.largest);
  const multiStatus = detail ? detail.statusCounts.length > 1 : false;

  return (
    <aside className="cluster-analytics">
      <section className="panel cluster-side-panel">
        <h2>PATTERNS</h2>
        <div className="ca-rank-list">
          {stats.ranked.map(item => {
            const active = item.cluster.id === selected?.id;
            return (
              <button type="button" key={item.cluster.id} className={active ? "selected" : ""} onClick={() => selectCluster(item.cluster.id)}>
                <i style={{ background: item.color }} />
                <span className="ca-rank-main">
                  <b>{item.cluster.label}</b>
                  <small>
                    {item.cluster.size} · {pct(item.avgSim)} sim
                  </small>
                </span>
                <span className="ca-rank-bar" aria-hidden="true">
                  <span style={{ width: `${(item.cluster.size / maxRankSize) * 100}%`, background: item.color }} />
                </span>
                <strong>{pct(item.share, 0)}</strong>
              </button>
            );
          })}
          {!stats.ranked.length && <p className="empty">No clusters in this run.</p>}
        </div>

        <div className="ca-selected-block">
          <h2>SELECTED</h2>
          {selected && detail ? (
            <>
              <div className="ca-selected-head">
                <i style={{ background: selectedColor }} />
                <div>
                  <b>{selected.label}</b>
                  <p>
                    {selected.size} traces · avg {pct(detail.avg)} · {pct(detail.min)}–{pct(detail.max)}
                    {multiStatus
                      ? ` · ${detail.statusCounts.map(s => `${statusName(s.status as Status)} ${s.count}`).join(", ")}`
                      : detail.statusCounts[0]
                        ? ` · ${statusName(detail.statusCounts[0].status as Status)}`
                        : ""}
                  </p>
                </div>
              </div>

              <div className="ca-sim-inline" aria-label="Similarity histogram">
                {detail.bins.map((count, index) => {
                  const lo = 50 + index * 10;
                  return (
                    <div key={index} className="ca-sim-inline-bin" title={`${lo}–${lo + 10}%: ${count}`}>
                      <span style={{ height: `${Math.max(8, (count / maxBin) * 100)}%`, background: selectedColor, opacity: count ? 0.95 : 0.15 }} />
                    </div>
                  );
                })}
                <small>sim 50→100%</small>
              </div>

              <div className="ca-members-head">
                <span>
                  Members <em>{filteredMembers.length === selected.size ? selected.size : `${filteredMembers.length}/${selected.size}`}</em>
                </span>
                <input
                  type="search"
                  value={memberFilter}
                  onChange={event => setMemberFilter(event.target.value)}
                  placeholder="Filter…"
                  aria-label="Filter cluster members"
                />
              </div>
              <div className="cluster-members">
                {filteredMembers.map(member => (
                  <button type="button" key={member.trace_id} onClick={() => void openTrace(member.trace_id)}>
                    <span>
                      <b>
                        {member.representative ? "★ " : ""}
                        {member.trace_name}
                      </b>
                      <small>{short(member.trace_id)}</small>
                    </span>
                    <strong>{pct(member.similarity)}</strong>
                  </button>
                ))}
                {!filteredMembers.length && <p className="empty">No members match.</p>}
              </div>
            </>
          ) : (
            <p className="empty ca-empty-select">Select a pattern on the map or list.</p>
          )}
        </div>
      </section>
    </aside>
  );
}

function ClusterMap({
  result,
  selectedClusterId,
  selectCluster,
  openTrace,
}: {
  result: ClusterResult;
  selectedClusterId: string;
  selectCluster: (id: string) => void;
  openTrace: (id: string) => Promise<void>;
}) {
  const [viewport, setViewport] = useState({ x: 0, y: 0, scale: 1 });
  const [dragging, setDragging] = useState(false);
  const [hovered, setHovered] = useState<{ node: ClusterMapNode; left: number; top: number } | null>(null);
  const dragRef = useRef<{ pointerId: number; startX: number; startY: number; originX: number; originY: number } | null>(null);
  const dragMovedRef = useRef(false);
  const lastTapRef = useRef<{ id: string; at: number } | null>(null);

  const layout = useMemo(() => buildMapLayout(result), [result]);

  useEffect(() => {
    setViewport({ x: 0, y: 0, scale: 1 });
  }, [result.run_id]);

  const zoomAt = (factor: number, pointX = MAP_W / 2, pointY = MAP_H / 2) =>
    setViewport(current => {
      const scale = clamp(current.scale * factor, 0.45, 8);
      return {
        scale,
        x: pointX - ((pointX - current.x) * scale) / current.scale,
        y: pointY - ((pointY - current.y) * scale) / current.scale,
      };
    });

  const focusCluster = (clusterId: string) => {
    const center = layout.centers.find(item => item.id === clusterId);
    if (!center) return;
    const scale = 1.85;
    setViewport({
      scale,
      x: MAP_W / 2 - center.x * scale,
      y: MAP_H / 2 - center.y * scale,
    });
  };

  const showHover = (node: ClusterMapNode, event: React.PointerEvent<SVGCircleElement>) => {
    const bounds = event.currentTarget.ownerSVGElement?.parentElement?.getBoundingClientRect();
    if (!bounds) return;
    setHovered({
      node,
      left: clamp(event.clientX - bounds.left + 14, 12, bounds.width - 280),
      top: clamp(event.clientY - bounds.top + 14, 12, bounds.height - 170),
    });
  };

  const handleNodeClick = (node: ClusterMapNode) => {
    if (dragMovedRef.current) return;
    selectCluster(node.cluster.id);
    const now = Date.now();
    const last = lastTapRef.current;
    if (last && last.id === node.member.trace_id && now - last.at < 320) {
      lastTapRef.current = null;
      void openTrace(node.member.trace_id);
      return;
    }
    lastTapRef.current = { id: node.member.trace_id, at: now };
  };

  const hasSelection = !!selectedClusterId;

  return (
    <Panel title="SEMANTIC CLUSTER MAP" className="cluster-map-panel">
      <div className="cluster-map-heading">
        <p>Scroll to zoom · drag to pan · click selects · double-click opens trace</p>
        <span>
          {layout.nodes.length.toLocaleString()} nodes · {layout.centers.length} clusters
        </span>
      </div>
      <div className="cluster-map-wrap">
        <div className="cluster-map-tools" aria-label="Map zoom controls">
          <button type="button" onClick={() => zoomAt(1.3)} aria-label="Zoom in">
            +
          </button>
          <button type="button" onClick={() => zoomAt(1 / 1.3)} aria-label="Zoom out">
            −
          </button>
          <button type="button" onClick={() => setViewport({ x: 0, y: 0, scale: 1 })}>
            RESET
          </button>
          <button type="button" disabled={!selectedClusterId} onClick={() => selectedClusterId && focusCluster(selectedClusterId)} title="Focus selected cluster">
            FOCUS
          </button>
          <span>{Math.round(viewport.scale * 100)}%</span>
        </div>
        <svg
          className={`cluster-map ${dragging ? "dragging" : ""}`}
          viewBox={`0 0 ${MAP_W} ${MAP_H}`}
          role="img"
          aria-label={`Semantic map of ${result.cluster_count} trace clusters`}
          onWheel={event => {
            event.preventDefault();
            const bounds = event.currentTarget.getBoundingClientRect();
            zoomAt(event.deltaY < 0 ? 1.16 : 1 / 1.16, ((event.clientX - bounds.left) / bounds.width) * MAP_W, ((event.clientY - bounds.top) / bounds.height) * MAP_H);
          }}
          onPointerDown={event => {
            dragMovedRef.current = false;
            dragRef.current = {
              pointerId: event.pointerId,
              startX: event.clientX,
              startY: event.clientY,
              originX: viewport.x,
              originY: viewport.y,
            };
            event.currentTarget.setPointerCapture(event.pointerId);
            setDragging(true);
          }}
          onPointerMove={event => {
            const drag = dragRef.current;
            if (!drag || drag.pointerId !== event.pointerId) return;
            const bounds = event.currentTarget.getBoundingClientRect();
            const dx = ((event.clientX - drag.startX) / bounds.width) * MAP_W;
            const dy = ((event.clientY - drag.startY) / bounds.height) * MAP_H;
            if (Math.abs(dx) + Math.abs(dy) > 3) dragMovedRef.current = true;
            setViewport(current => ({ ...current, x: drag.originX + dx, y: drag.originY + dy }));
          }}
          onPointerUp={event => {
            if (dragRef.current?.pointerId === event.pointerId) {
              dragRef.current = null;
              event.currentTarget.releasePointerCapture(event.pointerId);
              setDragging(false);
            }
          }}
          onPointerCancel={() => {
            dragRef.current = null;
            setDragging(false);
          }}
          onClick={event => {
            if (dragMovedRef.current) return;
            if ((event.target as Element).tagName === "svg" || (event.target as Element).classList?.contains("cluster-map-bg")) {
              /* keep selection; empty space does not clear */
            }
          }}
        >
          <rect className="cluster-map-bg" x={0} y={0} width={MAP_W} height={MAP_H} fill="transparent" />
          <g transform={`translate(${viewport.x} ${viewport.y}) scale(${viewport.scale})`}>
            {/* Soft halos for cluster centers, stronger when selected */}
            <g className="cluster-halos">
              {layout.centers.map(center => {
                const active = center.id === selectedClusterId;
                const dimmed = hasSelection && !active;
                return (
                  <circle
                    key={`halo-${center.id}`}
                    cx={center.x}
                    cy={center.y}
                    r={18 + Math.sqrt(center.size) * 7}
                    fill={center.color}
                    fillOpacity={dimmed ? 0.02 : active ? 0.12 : 0.05}
                    style={{ pointerEvents: "none" }}
                  />
                );
              })}
            </g>

            <g className="cluster-edges">
              {layout.nodes.map(node => {
                const center = layout.centerById.get(node.cluster.id);
                if (!center || node.member.representative) return null;
                const active = node.cluster.id === selectedClusterId;
                const dimmed = hasSelection && !active;
                return (
                  <line
                    key={`edge-${node.member.trace_id}`}
                    x1={center.x}
                    y1={center.y}
                    x2={node.x}
                    y2={node.y}
                    stroke={node.color}
                    strokeOpacity={dimmed ? 0.04 : 0.1 + node.member.similarity * 0.28}
                    strokeWidth={active ? 1.4 : 1}
                  />
                );
              })}
            </g>

            <g className="cluster-nodes">
              {layout.nodes.map(node => {
                const active = node.cluster.id === selectedClusterId;
                const dimmed = hasSelection && !active;
                const isRep = node.member.representative;
                return (
                  <circle
                    key={node.member.trace_id}
                    cx={node.x}
                    cy={node.y}
                    r={node.radius + (active && isRep ? 2 : active ? 1 : 0)}
                    fill={node.color}
                    fillOpacity={dimmed ? 0.18 : active ? 1 : isRep ? 0.95 : 0.72}
                    stroke={isRep ? "#fff1df" : active ? node.color : "transparent"}
                    strokeWidth={isRep ? 2.4 : active ? 1.5 : 0}
                    strokeOpacity={dimmed ? 0.3 : 1}
                    tabIndex={0}
                    role="button"
                    aria-label={`${node.member.trace_name}, ${pct(node.member.similarity)} similarity`}
                    onPointerEnter={event => showHover(node, event)}
                    onPointerMove={event => showHover(node, event)}
                    onPointerLeave={() => setHovered(null)}
                    onClick={() => handleNodeClick(node)}
                    onKeyDown={event => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        selectCluster(node.cluster.id);
                        void openTrace(node.member.trace_id);
                      }
                    }}
                  >
                    <title>
                      {node.member.trace_name}
                      {"\n"}
                      {node.cluster.label}
                      {"\n"}
                      {pct(node.member.similarity)} similarity
                      {isRep ? "\nRepresentative" : ""}
                    </title>
                  </circle>
                );
              })}
            </g>

            <g className="cluster-labels" style={{ pointerEvents: "none" }}>
              {layout.centers.map(center => {
                const active = center.id === selectedClusterId;
                const dimmed = hasSelection && !active;
                if (dimmed && layout.centers.length > 6) return null;
                return (
                  <g key={`label-${center.id}`} opacity={dimmed ? 0.35 : 1}>
                    <text
                      x={center.x}
                      y={center.y - (16 + Math.sqrt(center.size) * 4)}
                      textAnchor="middle"
                      className={`cluster-label-text ${active ? "active" : ""}`}
                      fill={active ? "#fff1df" : "#c9b39a"}
                      fontSize={active ? 11 : 9}
                      fontWeight={active ? 600 : 500}
                    >
                      {truncateLabel(center.label, active ? 34 : 22)}
                    </text>
                    <text
                      x={center.x}
                      y={center.y - (16 + Math.sqrt(center.size) * 4) + 12}
                      textAnchor="middle"
                      fill={center.color}
                      fontSize={8}
                      opacity={0.9}
                    >
                      {center.size} traces
                    </text>
                  </g>
                );
              })}
            </g>
          </g>
        </svg>

        {hovered && (
          <aside className="cluster-map-tooltip" style={{ left: hovered.left, top: hovered.top }}>
            <b>{hovered.node.member.trace_name}</b>
            <small>{short(hovered.node.member.trace_id)}</small>
            <dl>
              <div>
                <dt>CLUSTER</dt>
                <dd>{hovered.node.cluster.label}</dd>
              </div>
              <div>
                <dt>STATUS</dt>
                <dd>{statusName(hovered.node.member.trace_status as Status)}</dd>
              </div>
              <div>
                <dt>SIMILARITY</dt>
                <dd>{pct(hovered.node.member.similarity)}</dd>
              </div>
              <div>
                <dt>ROLE</dt>
                <dd>{hovered.node.member.representative ? "Representative" : "Member"}</dd>
              </div>
              <div>
                <dt>SIZE</dt>
                <dd>{hovered.node.cluster.size} traces</dd>
              </div>
            </dl>
            <span>Click to select · double-click to open</span>
          </aside>
        )}
      </div>
      {layout.truncated && (
        <p className="cluster-map-note">Map shows up to 1,200 nodes and 40 clusters for performance. Side analytics include the full run.</p>
      )}
    </Panel>
  );
}

function buildMapLayout(result: ClusterResult) {
  const nodes: ClusterMapNode[] = [];
  const centers: ClusterCenter[] = [];
  const centerById = new Map<string, ClusterCenter>();
  const visibleClusters = result.clusters.slice(0, 40);
  let remaining = 1200;

  const totalSize = visibleClusters.reduce((sum, c) => sum + c.size, 0) || 1;
  const weightSum = visibleClusters.reduce((s, c) => s + Math.max(0.35, Math.sqrt(c.size / totalSize)), 0) || 1;
  // Size-weighted angular layout so large patterns get more visual room.
  let angleCursor = -Math.PI / 2;
  const n = visibleClusters.length;

  visibleClusters.forEach((cluster, clusterIndex) => {
    const weight = Math.max(0.35, Math.sqrt(cluster.size / totalSize));
    const slice = n === 1 ? 0 : (Math.PI * 2 * weight) / weightSum;
    const angle = n === 1 ? 0 : angleCursor + slice / 2;
    angleCursor += slice;

    // Keep rings compact so clusters fill the canvas instead of floating in void.
    const orbit = n === 1 ? 0 : 165 + Math.min(90, Math.sqrt(cluster.size) * 11);
    const centerX = n === 1 ? MAP_W / 2 : MAP_W / 2 + Math.cos(angle) * orbit;
    const centerY = n === 1 ? MAP_H / 2 : MAP_H / 2 + Math.sin(angle) * orbit * 0.88;
    const color = colorFor(clusterIndex);

    const center: ClusterCenter = {
      id: cluster.id,
      x: centerX,
      y: centerY,
      color,
      label: cluster.label,
      size: cluster.size,
      index: clusterIndex,
    };
    centers.push(center);
    centerById.set(cluster.id, center);

    const ordered = [...cluster.members].sort((a, b) => {
      if (a.representative !== b.representative) return a.representative ? -1 : 1;
      return b.similarity - a.similarity;
    });
    const members = ordered.slice(0, Math.max(0, remaining));
    remaining -= members.length;

    const maxOrbit = n === 1 ? 180 : Math.min(100, 24 + Math.sqrt(members.length) * 12);
    members.forEach((member, memberIndex) => {
      const representative = member.trace_id === cluster.representative_trace_id || member.representative;
      const spiralIndex = representative ? 0 : memberIndex;
      const radius = representative ? 0 : Math.min(maxOrbit, 12 + Math.sqrt(spiralIndex) * (n === 1 ? 16 : 10));
      const memberAngle = spiralIndex * GOLDEN_ANGLE + angle;
      nodes.push({
        cluster,
        member,
        x: centerX + Math.cos(memberAngle) * radius,
        y: centerY + Math.sin(memberAngle) * radius,
        radius: representative ? 11 + Math.min(6, Math.log2(cluster.size + 1)) : 3.5 + member.similarity * 4,
        color,
        clusterIndex,
      });
    });
  });

  // Normalize into the viewBox with even padding so content isn't marooned mid-canvas.
  const pad = 48;
  const labelLift = 28;
  if (nodes.length) {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const node of nodes) {
      minX = Math.min(minX, node.x - node.radius);
      maxX = Math.max(maxX, node.x + node.radius);
      minY = Math.min(minY, node.y - node.radius - (node.member.representative ? labelLift : 0));
      maxY = Math.max(maxY, node.y + node.radius);
    }
    for (const center of centers) {
      minX = Math.min(minX, center.x - 20);
      maxX = Math.max(maxX, center.x + 20);
      minY = Math.min(minY, center.y - labelLift - 8);
      maxY = Math.max(maxY, center.y + 20);
    }
    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const scale = Math.min((MAP_W - pad * 2) / spanX, (MAP_H - pad * 2) / spanY);
    const offsetX = (MAP_W - spanX * scale) / 2 - minX * scale;
    const offsetY = (MAP_H - spanY * scale) / 2 - minY * scale;
    const mapPoint = (x: number, y: number) => ({ x: x * scale + offsetX, y: y * scale + offsetY });
    for (const node of nodes) {
      const p = mapPoint(node.x, node.y);
      node.x = p.x;
      node.y = p.y;
      node.radius = Math.max(3, node.radius * Math.min(1.15, Math.max(0.85, scale)));
    }
    for (const center of centers) {
      const p = mapPoint(center.x, center.y);
      center.x = p.x;
      center.y = p.y;
    }
  }

  const totalMembers = result.clusters.reduce((count, cluster) => count + cluster.members.length, 0);
  return {
    nodes,
    centers,
    centerById,
    truncated: result.clusters.length > visibleClusters.length || nodes.length < totalMembers,
  };
}
