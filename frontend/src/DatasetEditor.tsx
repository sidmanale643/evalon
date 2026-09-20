import { DragEvent, useEffect, useMemo, useRef, useState } from "react";
import Papa from "papaparse";
import { parse as parseYaml, stringify as stringifyYaml } from "yaml";
import type { Dataset } from "./types";

type FileFormat = "json" | "yaml" | "csv" | "xlsx";
type Cell = string;
type DataRow = Record<string, Cell>;

const ACCEPTED_FILES = ".json,.yaml,.yml,.csv,.xlsx";

function formatFromName(name: string): FileFormat | null {
  const extension = name.split(".").pop()?.toLowerCase();
  if (extension === "yml" || extension === "yaml") return "yaml";
  if (extension === "json" || extension === "csv" || extension === "xlsx") return extension;
  return null;
}

function cellValue(value: unknown): Cell {
  if (value === null || value === undefined) return "";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function recordsFrom(value: unknown): { records: unknown[]; wrapper: string | null } {
  if (Array.isArray(value)) return { records: value, wrapper: null };
  if (value && typeof value === "object") {
    const object = value as Record<string, unknown>;
    const arrayEntry = Object.entries(object).find(([, item]) => Array.isArray(item));
    if (arrayEntry) return { records: arrayEntry[1] as unknown[], wrapper: arrayEntry[0] };
    return { records: [object], wrapper: null };
  }
  throw new Error("The file must contain a list of records or an object containing a list.");
}

function normalizeRecords(records: unknown[]): { columns: string[]; rows: DataRow[] } {
  const objects = records.map(item => item && typeof item === "object" && !Array.isArray(item) ? item as Record<string, unknown> : { value: item });
  const columns = [...new Set(objects.flatMap(item => Object.keys(item)))];
  if (!columns.length && records.length) columns.push("value");
  return { columns, rows: objects.map(item => Object.fromEntries(columns.map(column => [column, cellValue(item[column])]))) };
}

function typedValue(value: string): unknown {
  const trimmed = value.trim();
  if (trimmed === "") return "";
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (trimmed === "null") return null;
  if (/^-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?$/.test(trimmed)) return Number(trimmed);
  if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
    try { return JSON.parse(trimmed); } catch { return value; }
  }
  return value;
}

function outputRecords(rows: DataRow[], columns: string[], format: FileFormat) {
  return rows.map(row => Object.fromEntries(columns.map(column => [column, format === "csv" ? row[column] ?? "" : typedValue(row[column] ?? "")])));
}

function downloadBlob(content: BlobPart, mime: string, filename: string) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export default function DatasetEditor({ datasets, dataset, datasetId, setDatasetId, project, save, run }: { datasets: Dataset[]; dataset?: Dataset; datasetId: string; setDatasetId: (id: string) => void; project: string; save: (value: { name: string; target_ref: string; description: string; cases: Record<string, unknown>[] }) => Promise<void>; run: () => void }) {
  const picker = useRef<HTMLInputElement>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const [rows, setRows] = useState<DataRow[]>([]);
  const [filename, setFilename] = useState("");
  const [format, setFormat] = useState<FileFormat>("json");
  const [wrapper, setWrapper] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [dragging, setDragging] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [datasetName, setDatasetName] = useState("");
  const [targetRef, setTargetRef] = useState("");
  const [description, setDescription] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!dataset) return;
    setDatasetName(dataset.name);
    setTargetRef(dataset.target === "—" ? "" : dataset.target);
    setDescription(dataset.description);
  }, [dataset]);

  const visibleRows = useMemo(() => rows.map((row, index) => ({ row, index })).filter(({ row }) => !query || Object.values(row).some(value => value.toLowerCase().includes(query.toLowerCase()))), [rows, query]);

  async function loadFile(file: File) {
    const nextFormat = formatFromName(file.name);
    if (!nextFormat) { setError("Unsupported file. Choose YAML, JSON, CSV, or XLSX."); return; }
    try {
      let normalized: { columns: string[]; rows: DataRow[] };
      let nextWrapper: string | null = null;
      if (nextFormat === "xlsx") {
        const XLSX = await import("@e965/xlsx");
        const workbook = XLSX.read(await file.arrayBuffer(), { type: "array" });
        const firstSheet = workbook.SheetNames[0];
        if (!firstSheet) throw new Error("The workbook does not contain a sheet.");
        normalized = normalizeRecords(XLSX.utils.sheet_to_json(workbook.Sheets[firstSheet], { defval: "", raw: false }));
      } else if (nextFormat === "csv") {
        const result = Papa.parse<Record<string, unknown>>(await file.text(), { header: true, skipEmptyLines: "greedy", transformHeader: header => header.trim() });
        if (result.errors.length) throw new Error(result.errors[0].message);
        normalized = normalizeRecords(result.data);
      } else {
        const raw = nextFormat === "json" ? JSON.parse(await file.text()) : parseYaml(await file.text());
        const extracted = recordsFrom(raw);
        nextWrapper = extracted.wrapper;
        normalized = normalizeRecords(extracted.records);
      }
      setColumns(normalized.columns);
      setRows(normalized.rows);
      setFilename(file.name);
      setFormat(nextFormat);
      setWrapper(nextWrapper);
      setQuery("");
      setDirty(false);
      setError("");
      setMessage(`${normalized.rows.length} rows loaded from ${file.name}`);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The file could not be read.");
      setMessage("");
    }
  }

  function drop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) void loadFile(file);
  }

  function updateCell(rowIndex: number, column: string, value: string) {
    setRows(current => current.map((row, index) => index === rowIndex ? { ...row, [column]: value } : row));
    setDirty(true);
  }

  function renameColumn(index: number, value: string) {
    const oldName = columns[index];
    const nextName = value.trim();
    if (!nextName || (nextName !== oldName && columns.includes(nextName))) return;
    setColumns(current => current.map((column, currentIndex) => currentIndex === index ? nextName : column));
    setRows(current => current.map(row => {
      const next = { ...row, [nextName]: row[oldName] ?? "" };
      if (nextName !== oldName) delete next[oldName];
      return next;
    }));
    setDirty(true);
  }

  function addColumn() {
    let index = columns.length + 1;
    while (columns.includes(`field_${index}`)) index += 1;
    const name = `field_${index}`;
    setColumns(current => [...current, name]);
    setRows(current => current.map(row => ({ ...row, [name]: "" })));
    setDirty(true);
  }

  function removeColumn(column: string) {
    setColumns(current => current.filter(item => item !== column));
    setRows(current => current.map(row => Object.fromEntries(Object.entries(row).filter(([key]) => key !== column))));
    setDirty(true);
  }

  function addRow() {
    const activeColumns = columns.length ? columns : ["input", "expected_output"];
    if (!columns.length) setColumns(activeColumns);
    setRows(current => [...current, Object.fromEntries(activeColumns.map(column => [column, ""]))]);
    setDirty(true);
  }

  function removeRow(index: number) {
    setRows(current => current.filter((_, currentIndex) => currentIndex !== index));
    setDirty(true);
  }

  async function exportFile() {
    if (!columns.length) return;
    const records = outputRecords(rows, columns, format);
    const base = (filename || dataset?.name || "dataset").replace(/\.(json|ya?ml|csv|xlsx)$/i, "");
    if (format === "xlsx") {
      const XLSX = await import("@e965/xlsx");
      const workbook = XLSX.utils.book_new();
      XLSX.utils.book_append_sheet(workbook, XLSX.utils.json_to_sheet(records), "Dataset");
      XLSX.writeFile(workbook, `${base}.xlsx`);
    } else if (format === "csv") {
      downloadBlob(Papa.unparse(records), "text/csv;charset=utf-8", `${base}.csv`);
    } else {
      const value = wrapper ? { [wrapper]: records } : records;
      const content = format === "json" ? JSON.stringify(value, null, 2) : stringifyYaml(value);
      downloadBlob(content, format === "json" ? "application/json" : "application/yaml", `${base}.${format === "yaml" ? "yaml" : "json"}`);
    }
    setDirty(false);
    setMessage(`Downloaded ${base}.${format === "yaml" ? "yaml" : format}`);
  }

  async function saveToEvalon() {
    if (!datasetName.trim() || !targetRef.trim() || !rows.length) {
      setError("Dataset name, target callable, and at least one row are required.");
      return;
    }
    setSaving(true);
    setError("");
    try {
      await save({ name: datasetName.trim(), target_ref: targetRef.trim(), description: description.trim(), cases: outputRecords(rows, columns, "json") });
      setDirty(false);
      setMessage(`${datasetName.trim()} saved to ${project}`);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The dataset could not be saved.");
    } finally {
      setSaving(false);
    }
  }

  return <>
    <div className="view-toolbar dataset-toolbar">
      <div><h1>DATASET WORKBENCH</h1><small>{filename ? `${filename}${dirty ? " • UNSAVED CHANGES" : " • LOADED"}` : "LOCAL FILE EDITOR"}</small></div>
      <div>
        <input ref={picker} className="file-input" type="file" accept={ACCEPTED_FILES} onChange={event => { const file = event.target.files?.[0]; if (file) void loadFile(file); event.target.value = ""; }} />
        <button className="dither-button primary" type="button" onClick={() => picker.current?.click()}>LOAD FILE</button>
        <button className="dither-button" type="button" disabled={!columns.length} onClick={exportFile}>DOWNLOAD {format.toUpperCase()}</button>
      </div>
    </div>

    <section className="dataset-context">
      <label>DATASET RECORD<select value={datasetId} disabled={!datasets.length} onChange={event => setDatasetId(event.target.value)}>{datasets.length ? datasets.map(item => <option key={item.id} value={item.id}>{item.name}</option>) : <option value="">NO STORED DATASETS</option>}</select></label>
      <label>NEW DATASET NAME<input value={datasetName} onChange={event => setDatasetName(event.target.value)} placeholder="support regression" /></label>
      <label>TARGET CALLABLE<input value={targetRef} onChange={event => setTargetRef(event.target.value)} placeholder="my_agent:run" /></label>
      <label>DESCRIPTION<input value={description} onChange={event => setDescription(event.target.value)} placeholder="optional" /></label>
      <b>{dataset?.cases ?? 0} STORED CASES</b>
    </section>

    {!columns.length ? <div className={`dataset-dropzone ${dragging ? "dragging" : ""}`} onDragEnter={event => { event.preventDefault(); setDragging(true); }} onDragOver={event => event.preventDefault()} onDragLeave={() => setDragging(false)} onDrop={drop}>
      <div className="file-glyph" aria-hidden="true">{`{…}`}</div>
      <h2>DROP A DATASET HERE</h2>
      <p>Open a YAML, JSON, CSV, or XLSX file. The file is processed locally in your browser.</p>
      <button className="dither-button primary" type="button" onClick={() => picker.current?.click()}>CHOOSE FILE</button>
      <button className="text-button" type="button" onClick={addRow}>or start with an empty dataset</button>
    </div> : <>
      <div className="dataset-stats">
        <span><b>{rows.length}</b> ROWS</span><span><b>{columns.length}</b> COLUMNS</span><span><b>{format.toUpperCase()}</b> FORMAT</span>
        <input value={query} onChange={event => setQuery(event.target.value)} placeholder="Filter across all fields…" aria-label="Filter dataset rows" />
      </div>
      <section className={`dataset-grid-panel ${dragging ? "dragging" : ""}`} onDragEnter={event => { event.preventDefault(); setDragging(true); }} onDragOver={event => event.preventDefault()} onDragLeave={() => setDragging(false)} onDrop={drop}>
        <div className="dataset-grid-wrap"><table className="dataset-grid"><thead><tr><th className="row-number">#</th>{columns.map((column, index) => <th key={`${column}-${index}`}><div><input value={column} aria-label={`Column ${index + 1} name`} onChange={event => renameColumn(index, event.target.value)} /><button type="button" title={`Delete ${column} column`} aria-label={`Delete ${column} column`} onClick={() => removeColumn(column)}>×</button></div></th>)}<th className="grid-add"><button type="button" onClick={addColumn}>＋ COLUMN</button></th></tr></thead>
          <tbody>{visibleRows.map(({ row, index }) => <tr key={index}><td className="row-number"><span>{index + 1}</span><button type="button" title={`Delete row ${index + 1}`} aria-label={`Delete row ${index + 1}`} onClick={() => removeRow(index)}>×</button></td>{columns.map(column => <td key={column}><textarea rows={1} value={row[column] ?? ""} aria-label={`Row ${index + 1}, ${column}`} onChange={event => updateCell(index, column, event.target.value)} /></td>)}<td className="grid-spacer" /></tr>)}</tbody></table>
          {!visibleRows.length && <p className="dataset-no-results">No rows match “{query}”.</p>}
        </div>
        <button className="add-row" type="button" onClick={addRow}>＋ ADD ROW</button>
      </section>
    </>}
    {(error || message) && <p className={`dataset-message ${error ? "error" : ""}`} role="status">{error || message}</p>}
    <div className="actions dataset-actions"><button className="dither-button" type="button" onClick={() => picker.current?.click()}>REPLACE FILE</button><button className="dither-button" type="button" disabled={!columns.length} onClick={addRow}>ADD ROW</button><button className="dither-button" type="button" disabled={saving || !rows.length} onClick={saveToEvalon}>{saving ? "SAVING…" : "SAVE TO EVALON"}</button><button className="dither-button primary" type="button" disabled={!datasets.length} onClick={run}>USE IN NEW EVALUATION</button><span>Saved datasets can be reused across evaluation runs.</span></div>
  </>;
}
