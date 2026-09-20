"""Evaluation workspace queries and actions for the Evalon TUI.

Observability data is intentionally read through :class:`ObservabilityStore`.
This module owns the separate, writable evaluation store so the TUI can capture
cases, start background runs, and inspect results without mutating traces.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Label, Static

if TYPE_CHECKING:
    from evalon.tui.store import TraceDetail


@dataclass(slots=True)
class DatasetSummary:
    id: str
    name: str
    description: str | None
    version: int
    case_count: int
    updated_at: str | None
    last_run_id: str | None
    recent_pass_rate: float | None


@dataclass(slots=True)
class EvalRunSummary:
    id: str
    name: str
    project: str
    status: str
    dataset_id: str
    dataset_version_id: str
    suite_id: str | None
    baseline_run_id: str | None
    aggregate_score: float | None
    candidate_cost_usd: float
    judge_cost_usd: float
    created_at: str | None
    started_at: str | None
    ended_at: str | None
    case_count: int
    status_counts: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class JudgeSummary:
    id: str
    name: str
    version: str
    evaluator_type: str
    required: bool
    suite_id: str
    suite_name: str
    project: str
    threshold: float | None
    usage_count: int
    failure_rate: float | None
    average_cost: float
    average_latency_ms: float
    configuration: dict[str, Any]
    recent_results: list[dict[str, Any]]


@dataclass(slots=True)
class SuiteOption:
    id: str
    name: str
    project: str
    dataset_id: str
    target_ref: str
    case_count: int
    evaluator_count: int
    llm_judge_count: int
    static_count: int
    python_count: int

    @property
    def has_paid_judges(self) -> bool:
        return self.llm_judge_count > 0

    @property
    def estimated_judge_calls(self) -> int:
        return self.case_count * self.llm_judge_count


@dataclass(slots=True)
class TraceCaptureRequest:
    dataset_name: str
    case_id: str
    case_input: Any
    expected_output: Any
    use_trace_output_as_expected: bool
    use_trace_output_as_reference: bool
    tags: list[str]
    notes: str | None
    metadata: dict[str, Any]


@dataclass(slots=True)
class RunEvaluationRequest:
    suite_id: str
    concurrency: int
    run_name: str | None = None
    static_only: bool = False
    confirm_paid_judges: bool = False


@dataclass(slots=True)
class EvaluatorSelection:
    catalog_id: str
    values: dict[str, Any] = field(default_factory=dict)
    role: str = "required"


@dataclass(slots=True)
class ConfigureSuiteRequest:
    dataset_id: str
    project: str
    suite_name: str
    target_ref: str
    selections: list[EvaluatorSelection]
    suite_id: str | None = None
    start_run: bool = False
    concurrency: int = 1
    run_name: str | None = None
    confirm_paid_judges: bool = False


class ConfigureEvaluatorsDialog(ModalScreen[ConfigureSuiteRequest | None]):
    """Select predefined static and LLM evaluators, fill params, save to a suite."""

    CSS = """
    ConfigureEvaluatorsDialog { align: center middle; }
    #configure-dialog {
        width: 96;
        height: 90%;
        max-height: 46;
        padding: 1 2;
        background: #0b0502;
        border: tall #ff7a18;
    }
    #configure-dialog Input, #configure-dialog Checkbox { margin: 0 0 1 0; }
    #configure-scroll { height: 1fr; }
    #configure-hint, #configure-section {
        color: #d9a069;
        height: auto;
        margin: 0 0 1 0;
    }
    .catalog-block {
        height: auto;
        margin: 0 0 1 0;
        padding: 0 0 0 1;
        border-left: tall #5a2f12;
    }
    .catalog-params { height: auto; margin-left: 2; }
    #configure-actions { height: 3; align: right middle; }
    #configure-actions Button { margin-left: 1; }
    """

    def __init__(
        self,
        *,
        dataset_id: str = "",
        dataset_name: str = "",
        project: str = "",
        suite_id: str = "",
        suite_name: str = "",
        target_ref: str = "",
        catalog: list[Any] | None = None,
    ) -> None:
        super().__init__()
        self.dataset_id = dataset_id
        self.dataset_name = dataset_name
        self.project = project
        self.suite_id = suite_id
        self.suite_name = suite_name or (
            f"{dataset_name} suite" if dataset_name else ""
        )
        self.target_ref = target_ref
        self.catalog = list(catalog or [])

    def compose(self) -> ComposeResult:
        with Vertical(id="configure-dialog"):
            yield Label("CONFIGURE EVALUATORS")
            yield Static(
                "Pick predefined static checks and LLM judges, fill required "
                "values, and bind them to a suite for this dataset.",
                id="configure-hint",
            )
            with VerticalScroll(id="configure-scroll"):
                yield Input(
                    value=self.dataset_id,
                    placeholder="dataset id",
                    id="configure-dataset-id",
                )
                yield Input(
                    value=self.project,
                    placeholder="project",
                    id="configure-project",
                )
                yield Input(
                    value=self.suite_name,
                    placeholder="suite name",
                    id="configure-suite-name",
                )
                yield Input(
                    value=self.suite_id,
                    placeholder="existing suite id (blank = create)",
                    id="configure-suite-id",
                )
                yield Input(
                    value=self.target_ref,
                    placeholder="target callable  module:function",
                    id="configure-target",
                )
                yield Static("STATIC EVALUATORS", id="configure-section")
                for entry in self.catalog:
                    kind = getattr(entry.evaluator_type, "value", entry.evaluator_type)
                    if kind == "static":
                        yield from self._entry_block(entry)
                yield Static("LLM JUDGES")
                for entry in self.catalog:
                    kind = getattr(entry.evaluator_type, "value", entry.evaluator_type)
                    if kind == "llm_judge":
                        yield from self._entry_block(entry)
                yield Input(
                    value="1",
                    placeholder="concurrency when starting a run",
                    id="configure-concurrency",
                )
                yield Input(
                    placeholder="optional run name",
                    id="configure-run-name",
                )
                yield Checkbox(
                    "I confirm paid LLM judge calls if starting a run",
                    id="configure-paid-confirm",
                )
            with Horizontal(id="configure-actions"):
                yield Button("Cancel", id="configure-cancel")
                yield Button("Save suite", id="configure-save")
                yield Button(
                    "Save & run",
                    id="configure-save-run",
                    variant="success",
                )

    @staticmethod
    def _widget_key(entry_id: str) -> str:
        """Textual CSS ids cannot contain dots."""
        return entry_id.replace(".", "__")

    def _entry_block(self, entry: Any) -> ComposeResult:
        key = self._widget_key(entry.id)
        with Vertical(classes="catalog-block"):
            yield Checkbox(
                f"{entry.name}  —  {entry.description}",
                id=f"catalog-{key}",
            )
            yield Checkbox(
                "Required (uncheck for advisory)",
                value=True,
                id=f"role-{key}",
            )
            with Vertical(classes="catalog-params"):
                for spec in entry.parameters:
                    default = "" if spec.default is None else str(spec.default)
                    if spec.kind == "boolean":
                        yield Checkbox(
                            f"{spec.name}: {spec.description or spec.name}",
                            value=bool(spec.default),
                            id=f"param-{key}-{spec.name}",
                        )
                    else:
                        placeholder = spec.description or spec.name
                        if spec.choices:
                            placeholder = (
                                f"{placeholder} ({', '.join(spec.choices)})"
                            )
                        if not spec.required:
                            placeholder = f"{placeholder} [optional]"
                        yield Input(
                            value=default,
                            placeholder=f"{spec.name}: {placeholder}",
                            id=f"param-{key}-{spec.name}",
                        )

    def on_mount(self) -> None:
        self.query_one("#configure-target", Input).focus()

    def _collect(self, *, start_run: bool) -> ConfigureSuiteRequest | None:
        dataset_id = self.query_one("#configure-dataset-id", Input).value.strip()
        project = self.query_one("#configure-project", Input).value.strip()
        suite_name = self.query_one("#configure-suite-name", Input).value.strip()
        suite_id = self.query_one("#configure-suite-id", Input).value.strip() or None
        target_ref = self.query_one("#configure-target", Input).value.strip()
        if not dataset_id:
            self.notify("Dataset id is required.", severity="error")
            return None
        if not project:
            self.notify("Project is required.", severity="error")
            return None
        if not suite_name:
            self.notify("Suite name is required.", severity="error")
            return None
        if not target_ref or ":" not in target_ref:
            self.notify(
                "Target must use module:callable syntax.",
                severity="error",
            )
            return None
        selections: list[EvaluatorSelection] = []
        for entry in self.catalog:
            key = self._widget_key(entry.id)
            checkbox = self.query_one(f"#catalog-{key}", Checkbox)
            if not checkbox.value:
                continue
            role_box = self.query_one(f"#role-{key}", Checkbox)
            values: dict[str, Any] = {}
            for spec in entry.parameters:
                widget_id = f"#param-{key}-{spec.name}"
                if spec.kind == "boolean":
                    values[spec.name] = self.query_one(widget_id, Checkbox).value
                    continue
                raw = self.query_one(widget_id, Input).value.strip()
                if not raw:
                    if spec.required:
                        self.notify(
                            f"{entry.name}: {spec.name} is required.",
                            severity="error",
                        )
                        return None
                    continue
                if spec.kind == "number":
                    try:
                        values[spec.name] = (
                            float(raw) if "." in raw else int(raw)
                        )
                    except ValueError:
                        self.notify(
                            f"{entry.name}: {spec.name} must be numeric.",
                            severity="error",
                        )
                        return None
                else:
                    values[spec.name] = raw
            selections.append(
                EvaluatorSelection(
                    catalog_id=entry.id,
                    values=values,
                    role="required" if role_box.value else "advisory",
                )
            )
        if not selections:
            self.notify("Select at least one evaluator.", severity="error")
            return None
        try:
            concurrency = int(
                self.query_one("#configure-concurrency", Input).value.strip()
                or "1"
            )
        except ValueError:
            self.notify("Concurrency must be an integer.", severity="error")
            return None
        if concurrency < 1:
            self.notify("Concurrency must be at least 1.", severity="error")
            return None
        confirm_paid = self.query_one("#configure-paid-confirm", Checkbox).value
        has_llm = any(
            item.catalog_id.startswith("llm.") for item in selections
        )
        if start_run and has_llm and not confirm_paid:
            self.notify(
                "Confirm paid LLM judge calls to start a run.",
                severity="error",
            )
            return None
        run_name = (
            self.query_one("#configure-run-name", Input).value.strip() or None
        )
        return ConfigureSuiteRequest(
            dataset_id=dataset_id,
            project=project,
            suite_name=suite_name,
            target_ref=target_ref,
            selections=selections,
            suite_id=suite_id,
            start_run=start_run,
            concurrency=concurrency,
            run_name=run_name,
            confirm_paid_judges=confirm_paid,
        )

    @on(Button.Pressed, "#configure-cancel")
    def cancel_pressed(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#configure-save")
    def save_pressed(self) -> None:
        request = self._collect(start_run=False)
        if request is not None:
            self.dismiss(request)

    @on(Button.Pressed, "#configure-save-run")
    def save_run_pressed(self) -> None:
        request = self._collect(start_run=True)
        if request is not None:
            self.dismiss(request)


class RunEvaluationDialog(ModalScreen[RunEvaluationRequest | None]):
    """Collect run configuration and require consent only for paid judges."""

    CSS = """
    RunEvaluationDialog { align: center middle; }
    #run-dialog {
        width: 88;
        height: auto;
        max-height: 90%;
        padding: 1 2;
        background: #0b0502;
        border: tall #ff7a18;
    }
    #run-dialog Input, #run-dialog Checkbox { margin: 1 0; }
    #run-suite-list, #run-estimate {
        height: auto;
        color: #d9a069;
        margin: 0 0 1 0;
    }
    #run-actions { height: 3; align: right middle; }
    #run-actions Button { margin-left: 1; }
    """

    def __init__(
        self,
        suites: list[SuiteOption],
        *,
        default_suite_id: str = "",
    ) -> None:
        super().__init__()
        self.suites = suites
        self.default_suite_id = default_suite_id
        self._by_key = {item.id: item for item in suites}
        self._by_name: dict[str, SuiteOption] = {}
        for item in suites:
            self._by_name.setdefault(item.name, item)

    def compose(self) -> ComposeResult:
        default = self.default_suite_id
        if not default and len(self.suites) == 1:
            default = self.suites[0].id
        suite_lines = (
            "\n".join(
                (
                    f"  {item.id[:12]}…  {item.name}  /  {item.project}  /  "
                    f"{item.case_count} cases  /  "
                    f"{item.static_count} static  {item.python_count} python  "
                    f"{item.llm_judge_count} judges"
                )
                for item in self.suites[:12]
            )
            if self.suites
            else "  No suites are stored yet. Create one with the Python API or CLI."
        )
        with Vertical(id="run-dialog"):
            yield Label("RUN EVALUATION")
            yield Static(
                "Candidates and judges execute in a background worker. "
                "Closing the TUI does not cancel a running worker."
            )
            yield Static(f"AVAILABLE SUITES\n{suite_lines}", id="run-suite-list")
            yield Input(
                value=default,
                placeholder="suite ID or unique suite name",
                id="run-suite",
            )
            yield Input(value="1", placeholder="concurrency", id="run-concurrency")
            yield Input(placeholder="optional run name", id="run-name")
            yield Checkbox(
                "Static evaluators only (skip LLM judges)", id="run-static-only"
            )
            yield Checkbox(
                "I confirm any paid LLM judge calls in this suite",
                id="run-paid-confirm",
            )
            yield Static("", id="run-estimate")
            with Horizontal(id="run-actions"):
                yield Button("Cancel", id="run-cancel")
                yield Button(
                    "Start background run", id="run-confirm", variant="success"
                )

    def on_mount(self) -> None:
        self.query_one("#run-suite", Input).focus()
        self._update_estimate()

    @on(Input.Changed, "#run-suite")
    def suite_changed(self) -> None:
        self._update_estimate()

    @on(Checkbox.Changed, "#run-static-only")
    def static_only_changed(self) -> None:
        self._update_estimate()

    def _resolve_suite(self, value: str) -> SuiteOption | None:
        text = value.strip()
        if not text:
            return None
        if text in self._by_key:
            return self._by_key[text]
        matches = [item for item in self.suites if item.name == text]
        if len(matches) == 1:
            return matches[0]
        return None

    def _update_estimate(self) -> None:
        suite = self._resolve_suite(self.query_one("#run-suite", Input).value)
        static_only = self.query_one("#run-static-only", Checkbox).value
        if suite is None:
            self.query_one("#run-estimate", Static).update(
                "Select a suite to estimate case and judge load."
            )
            return
        judge_calls = 0 if static_only else suite.estimated_judge_calls
        self.query_one("#run-estimate", Static).update(
            f"Estimate: {suite.case_count} candidate cases"
            + (
                f", {judge_calls} paid judge calls"
                if judge_calls
                else ", no paid judge calls"
            )
            + f"  //  target {suite.target_ref}"
        )

    @on(Button.Pressed, "#run-cancel")
    def cancel_pressed(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#run-confirm")
    def confirm_pressed(self) -> None:
        suite_text = self.query_one("#run-suite", Input).value.strip()
        if not suite_text:
            self.notify("A suite ID or name is required.", severity="error")
            return
        suite = self._resolve_suite(suite_text)
        try:
            concurrency = int(self.query_one("#run-concurrency", Input).value)
        except ValueError:
            self.notify("Concurrency must be an integer.", severity="error")
            return
        if concurrency < 1:
            self.notify("Concurrency must be at least 1.", severity="error")
            return
        static_only = self.query_one("#run-static-only", Checkbox).value
        confirm_paid = self.query_one("#run-paid-confirm", Checkbox).value
        if (
            suite is not None
            and suite.has_paid_judges
            and not static_only
            and not confirm_paid
        ):
            self.notify(
                "Confirm paid LLM judge calls, or enable static-only mode.",
                severity="error",
            )
            return
        run_name = self.query_one("#run-name", Input).value.strip() or None
        self.dismiss(
            RunEvaluationRequest(
                suite_id=suite.id if suite is not None else suite_text,
                concurrency=concurrency,
                run_name=run_name,
                static_only=static_only,
                confirm_paid_judges=confirm_paid,
            )
        )


class TraceCaptureDialog(ModalScreen[TraceCaptureRequest | None]):
    """Confirm a redacted trace-to-dataset capture without silent expected promotion."""

    CSS = """
    TraceCaptureDialog { align: center middle; }
    #capture-dialog {
        width: 92;
        height: auto;
        max-height: 92%;
        padding: 1 2;
        background: #0b0502;
        border: tall #ff7a18;
    }
    #capture-dialog Input { margin: 1 0; }
    #capture-note, #capture-provenance {
        color: #d9a069;
        height: auto;
        margin-bottom: 1;
    }
    #capture-actions { height: 3; align: right middle; }
    #capture-actions Button { margin-left: 1; }
    """

    def __init__(
        self,
        default_dataset_name: str,
        detail: TraceDetail,
        *,
        warning: str | None = None,
    ) -> None:
        super().__init__()
        self.default_dataset_name = default_dataset_name
        self.detail = detail
        self.warning = warning

    def compose(self) -> ComposeResult:
        trace = self.detail.trace
        provenance = (
            f"SOURCE TRACE  {trace.get('id')}\n"
            f"PROJECT  {trace.get('project') or '—'}    "
            f"STATUS  {trace.get('status') or '—'}    "
            f"STARTED  {trace.get('started_at') or '—'}\n"
            f"SPANS  {len(self.detail.spans)}    "
            f"EVENTS  {len(self.detail.events)}"
        )
        if self.warning:
            provenance = f"WARNING  {self.warning}\n\n{provenance}"
        with Vertical(id="capture-dialog"):
            yield Label("CAPTURE TRACE AS DATASET CASE")
            yield Static(
                "Review redacted JSON and remove irrelevant fields. Trace output "
                "is never stored as expected unless its checkbox is selected.",
                id="capture-note",
            )
            yield Static(provenance, id="capture-provenance")
            yield Input(
                value=self.default_dataset_name,
                placeholder="dataset name (creates if missing)",
                id="capture-dataset-name",
            )
            yield Input(
                value=f"trace-{trace.get('id')}",
                placeholder="stable case ID",
                id="capture-case-id",
            )
            yield Input(
                value=json.dumps(
                    trace.get("input"),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                ),
                placeholder="case input JSON",
                id="capture-input",
            )
            yield Input(
                placeholder="expected output JSON (blank means unset)",
                id="capture-expected",
            )
            yield Checkbox(
                "Use observed trace output as expected output",
                id="capture-use-expected",
            )
            yield Checkbox(
                "Use observed trace output as reference output",
                id="capture-use-reference",
            )
            yield Input(placeholder="tags separated by commas", id="capture-tags")
            yield Input(placeholder="notes", id="capture-notes")
            yield Input(
                value=json.dumps(
                    {
                        "capture": "trace",
                        "trace_name": trace.get("name"),
                        "trace_status": trace.get("status"),
                    },
                    separators=(",", ":"),
                    default=str,
                ),
                placeholder="metadata JSON",
                id="capture-metadata",
            )
            with Horizontal(id="capture-actions"):
                yield Button("Cancel", id="capture-cancel")
                yield Button(
                    "Capture case",
                    id="capture-confirm",
                    variant="success",
                )

    def on_mount(self) -> None:
        self.query_one("#capture-dataset-name", Input).focus()

    @on(Button.Pressed, "#capture-cancel")
    def cancel_pressed(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#capture-confirm")
    def confirm_pressed(self) -> None:
        name = self.query_one("#capture-dataset-name", Input).value.strip()
        if not name:
            self.notify("A dataset name is required.", severity="error")
            return
        case_id = self.query_one("#capture-case-id", Input).value.strip()
        if not case_id:
            self.notify("A stable case ID is required.", severity="error")
            return
        expected_text = self.query_one("#capture-expected", Input).value.strip()
        use_expected = self.query_one("#capture-use-expected", Checkbox).value
        if expected_text and use_expected:
            self.notify(
                "Provide expected JSON or confirm trace output, not both.",
                severity="error",
            )
            return
        try:
            case_input = json.loads(self.query_one("#capture-input", Input).value)
            expected_output = json.loads(expected_text) if expected_text else None
            metadata = json.loads(
                self.query_one("#capture-metadata", Input).value or "{}"
            )
        except json.JSONDecodeError as error:
            self.notify(f"Invalid JSON: {error}", severity="error")
            return
        if not isinstance(metadata, dict):
            self.notify("Metadata must be a JSON object.", severity="error")
            return
        tags = [
            item.strip()
            for item in self.query_one("#capture-tags", Input).value.split(",")
            if item.strip()
        ]
        notes = self.query_one("#capture-notes", Input).value.strip() or None
        self.dismiss(
            TraceCaptureRequest(
                dataset_name=name,
                case_id=case_id,
                case_input=case_input,
                expected_output=expected_output,
                use_trace_output_as_expected=use_expected,
                use_trace_output_as_reference=self.query_one(
                    "#capture-use-reference", Checkbox
                ).value,
                tags=tags,
                notes=notes,
                metadata=metadata,
            )
        )


class EvaluationWorkspaceStore:
    """TUI facade over ``evalon.evals.EvalStore`` and background runners."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._store: Any | None = None

    @property
    def store(self) -> Any:
        if self._store is None:
            module = importlib.import_module("evalon.evals")
            self._store = module.EvalStore(self.path)
        return self._store

    def suites(self) -> list[SuiteOption]:
        options: list[SuiteOption] = []
        for suite in self.store.list_suites():
            version = self.store.get_dataset_version(suite.dataset_id)
            evaluators = list(suite.evaluators)
            options.append(
                SuiteOption(
                    id=suite.id,
                    name=suite.name,
                    project=suite.project,
                    dataset_id=suite.dataset_id,
                    target_ref=suite.target_ref,
                    case_count=len(version.cases) if version is not None else 0,
                    evaluator_count=len(evaluators),
                    llm_judge_count=sum(
                        1
                        for item in evaluators
                        if str(item.evaluator_type.value) == "llm_judge"
                    ),
                    static_count=sum(
                        1
                        for item in evaluators
                        if str(item.evaluator_type.value) == "static"
                    ),
                    python_count=sum(
                        1
                        for item in evaluators
                        if str(item.evaluator_type.value) == "python"
                    ),
                )
            )
        return options

    def datasets(self) -> list[DatasetSummary]:
        summaries: list[DatasetSummary] = []
        for dataset in self.store.list_datasets():
            version = self.store.get_dataset_version(dataset.id)
            runs = self.store.list_runs(dataset_id=dataset.id, limit=20)
            terminal_cases = [
                case
                for run in runs
                for case in run.case_runs
                if getattr(case.status, "terminal", False)
            ]
            summaries.append(
                DatasetSummary(
                    id=dataset.id,
                    name=dataset.name,
                    description=dataset.description,
                    version=version.version if version is not None else 0,
                    case_count=len(version.cases) if version is not None else 0,
                    updated_at=dataset.updated_at,
                    last_run_id=runs[0].id if runs else None,
                    recent_pass_rate=(
                        sum(case.status.value == "passed" for case in terminal_cases)
                        / len(terminal_cases)
                        if terminal_cases
                        else None
                    ),
                )
            )
        return summaries

    def runs(self) -> list[EvalRunSummary]:
        summaries: list[EvalRunSummary] = []
        for run in self.store.list_runs(limit=200):
            counts: dict[str, int] = {}
            for case in run.case_runs:
                key = str(case.status.value)
                counts[key] = counts.get(key, 0) + 1
            summaries.append(
                EvalRunSummary(
                    id=run.id,
                    name=run.name or "evaluation",
                    project=run.project,
                    status=run.status.value,
                    dataset_id=run.dataset_id,
                    dataset_version_id=run.dataset_version_id,
                    suite_id=run.suite_id,
                    baseline_run_id=run.baseline_run_id,
                    aggregate_score=run.aggregate_score,
                    candidate_cost_usd=float(run.candidate_cost_usd or 0),
                    judge_cost_usd=float(run.judge_cost_usd or 0),
                    created_at=run.created_at,
                    started_at=run.started_at,
                    ended_at=run.ended_at,
                    case_count=len(run.case_runs),
                    status_counts=counts,
                )
            )
        return summaries

    def judges(self) -> list[JudgeSummary]:
        summaries: list[JudgeSummary] = []
        for suite in self.store.list_suites():
            runs = self.store.list_runs(suite_id=suite.id, limit=100)
            for evaluator in suite.evaluators:
                results = [
                    result
                    for run in runs
                    for case in run.case_runs
                    for result in case.results
                    if result.evaluator_id == evaluator.id
                    or (
                        result.evaluator_name == evaluator.name
                        and result.evaluator_version == evaluator.version
                    )
                ]
                summaries.append(
                    JudgeSummary(
                        id=evaluator.id,
                        name=evaluator.name,
                        version=evaluator.version,
                        evaluator_type=evaluator.evaluator_type.value,
                        required=evaluator.required,
                        suite_id=suite.id,
                        suite_name=suite.name,
                        project=suite.project,
                        threshold=evaluator.pass_threshold,
                        usage_count=len(results),
                        failure_rate=(
                            sum(
                                result.status.value in {"failed", "evaluator_error"}
                                for result in results
                            )
                            / len(results)
                            if results
                            else None
                        ),
                        average_cost=(
                            sum(result.cost_usd for result in results) / len(results)
                            if results
                            else 0.0
                        ),
                        average_latency_ms=(
                            sum(float(result.duration_ms or 0) for result in results)
                            / len(results)
                            if results
                            else 0.0
                        ),
                        configuration=dict(evaluator.configuration),
                        recent_results=[
                            {
                                "result_id": result.id,
                                "status": result.status.value,
                                "score": result.score,
                                "reason": result.reason,
                                "judge_trace_id": result.judge_trace_id,
                            }
                            for result in results[:10]
                        ],
                    )
                )
        return summaries

    def dataset_detail(self, dataset_id: str) -> Any | None:
        return self.store.get_dataset_version(dataset_id)

    def dataset_versions(self, dataset_id: str) -> list[Any]:
        return self.store.list_dataset_versions(dataset_id)

    def capture_warning(
        self, dataset_name: str, trace_id: str, case_input: Any
    ) -> str | None:
        dataset = next(
            (item for item in self.store.list_datasets() if item.name == dataset_name),
            None,
        )
        if dataset is None:
            return None
        version = self.store.get_dataset_version(dataset.id)
        if version is None:
            return None
        for case in version.cases:
            if case.source_trace_id == trace_id:
                return f"trace already captured as case {case.case_id!r}"
        duplicate = self.store.find_duplicate_case(
            version.id,
            input=case_input,
            source_trace_id=trace_id,
        )
        if duplicate is not None:
            return f"normalized input already present as case {duplicate.case_id!r}"
        return None

    def run_detail(self, run_id: str) -> Any | None:
        return self.store.get_run(run_id)

    def suite_for_dataset(self, dataset_id: str) -> str:
        suites = [
            suite
            for suite in self.store.list_suites()
            if suite.dataset_id == dataset_id
        ]
        return suites[0].id if len(suites) == 1 else ""

    def suite_details_for_dataset(self, dataset_id: str) -> Any | None:
        suites = [
            suite
            for suite in self.store.list_suites()
            if suite.dataset_id == dataset_id
        ]
        return suites[0] if len(suites) == 1 else None

    def catalog(self) -> list[Any]:
        module = importlib.import_module("evalon.evals")
        return list(module.list_catalog())

    def configure_suite(self, request: ConfigureSuiteRequest) -> Any:
        """Materialize catalog selections onto a suite (create or replace)."""
        module = importlib.import_module("evalon.evals")
        if not request.selections:
            raise ValueError("At least one evaluator selection is required")
        static_and_python: list[Any] = []
        judge_bindings: list[tuple[str, Any]] = []
        for selection in request.selections:
            evaluator, judge = module.materialize(
                selection.catalog_id,
                selection.values,
                role=selection.role,
            )
            if judge is not None:
                # Prefer reusing an existing judge with the same catalog preset
                # name + version when present; otherwise create a new row.
                existing = next(
                    (
                        item
                        for item in self.store.list_judge_definitions()
                        if item.name == judge.name
                        and item.version == judge.version
                        and item.provider == judge.provider
                        and item.model == judge.model
                        and item.rubric == judge.rubric
                    ),
                    None,
                )
                if existing is not None:
                    judge = existing
                    evaluator = module.judge_definition_to_evaluator(
                        judge,
                        role=selection.role,
                        evaluator_id=evaluator.id,
                    )
                else:
                    judge = self.store.create_judge_definition(judge)
                    evaluator = module.judge_definition_to_evaluator(
                        judge,
                        role=selection.role,
                        evaluator_id=evaluator.id,
                    )
                judge_bindings.append((judge.id, selection.role))
            static_and_python.append(evaluator)

        suite_id = request.suite_id
        if suite_id:
            suite = self.store.get_suite(suite_id)
            if suite is None:
                raise ValueError(f"Suite {suite_id!r} does not exist")
            if suite.dataset_id != request.dataset_id:
                raise ValueError(
                    "Suite dataset does not match the selected dataset"
                )
            self.store.update_suite_target(
                suite_id,
                target_ref=request.target_ref,
                name=request.suite_name,
                project=request.project,
            )
        else:
            suite = self.store.create_suite(
                module.EvalSuite(
                    name=request.suite_name,
                    project=request.project,
                    dataset_id=request.dataset_id,
                    target_ref=request.target_ref,
                    evaluators=[],
                )
            )
            suite_id = suite.id

        self.store.replace_suite_evaluators(suite_id, static_and_python)
        self.store.set_suite_judge_bindings(suite_id, judge_bindings)
        configured = self.store.get_suite(suite_id)
        if configured is None:
            raise ValueError(f"Suite {suite_id!r} disappeared after configure")
        return configured

    def run_suite(self, request: RunEvaluationRequest) -> Any:
        module = importlib.import_module("evalon.evals")
        suite = self.store.get_suite(request.suite_id)
        if suite is None:
            matches = [
                item
                for item in self.store.list_suites()
                if item.name == request.suite_id
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Suite {request.suite_id!r} was not found or is ambiguous"
                )
            suite = matches[0]
        if (
            not request.static_only
            and any(
                str(item.evaluator_type.value) == "llm_judge"
                for item in suite.evaluators
            )
            and not request.confirm_paid_judges
        ):
            raise ValueError("Paid LLM judge confirmation is required for this suite")
        options = module.RunOptions(
            concurrency=request.concurrency,
            run_name=request.run_name,
            static_only=request.static_only,
        )
        return module.start_background_run(self.path, suite.id, options=options)

    def capture_trace(self, request: TraceCaptureRequest, detail: TraceDetail) -> Any:
        module = importlib.import_module("evalon.evals")
        dataset = next(
            (
                item
                for item in self.store.list_datasets()
                if item.name == request.dataset_name
            ),
            None,
        )
        if dataset is None:
            dataset = self.store.create_dataset(
                module.Dataset(name=request.dataset_name)
            )
        trace = detail.trace
        trace_id = str(trace.get("id") or "trace")
        case = module.DatasetCase(
            case_id=request.case_id,
            input=request.case_input,
            expected_output=(
                trace.get("output")
                if request.use_trace_output_as_expected
                else request.expected_output
            ),
            reference_output=(
                trace.get("output") if request.use_trace_output_as_reference else None
            ),
            tags=request.tags,
            notes=request.notes,
            metadata=request.metadata,
            source_trace_id=trace_id,
            source_project=trace.get("project"),
            source_captured_at=trace.get("started_at"),
        )
        return module.DatasetService(self.store).add_case(
            dataset.id,
            case,
            change_note=f"Captured trace {trace_id}",
        )

    def cancel_run(self, run_id: str) -> bool:
        run = self.store.get_run(run_id)
        if run is None or getattr(run.status, "terminal", True):
            return False
        self.store.request_cancellation(run_id)
        return True

    def rerun(self, run_id: str, *, concurrency: int = 1) -> Any:
        """Rerun failed/errored cases as a new background worker run."""
        module = importlib.import_module("evalon.evals")
        original = self.store.get_run(run_id)
        if original is None:
            raise ValueError(f"Evaluation run {run_id!r} does not exist")
        if not original.suite_id:
            raise ValueError("Run has no suite and cannot be rerun")
        failed = {"failed", "execution_error", "evaluator_error"}
        selected = {
            item.case_id
            for item in original.case_runs
            if str(item.status.value) in failed
        }
        if not selected:
            raise ValueError("No failed or errored cases to rerun")
        options = module.RunOptions(
            concurrency=max(1, concurrency),
            case_ids=selected,
            run_name=f"Rerun of {original.id}",
            baseline_run_id=original.id,
        )
        return module.start_background_run(
            self.path,
            original.suite_id,
            options=options,
        )

    def evaluate_trace(self, trace_id: str, project: str) -> Any:
        dynamic = importlib.import_module("evalon.evals.dynamic")
        evaluators = [
            evaluator
            for suite in self.store.list_suites(project=project)
            for evaluator in suite.evaluators
        ]
        if not evaluators:
            raise ValueError(
                f"No evaluator definitions are configured for project {project!r}"
            )
        service = dynamic.DynamicEvaluationService(self.store)
        return service.evaluate_trace(trace_id, evaluators)

    def baseline_for(self, suite_id: str | None) -> Any | None:
        if not suite_id:
            return None
        return self.store.get_baseline(suite_id)

    def mark_baseline(self, run_id: str) -> None:
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f"Evaluation run {run_id!r} does not exist")
        if not run.suite_id:
            raise ValueError("Run has no suite and cannot become a baseline")
        if not getattr(run.status, "terminal", False):
            raise ValueError("Only completed runs can be marked as baseline")
        self.store.set_baseline(run.suite_id, run.id)

    def first_candidate_trace_id(self, run_id: str) -> str | None:
        run = self.store.get_run(run_id)
        if run is None:
            return None
        for preferred in ("failed", "execution_error", "evaluator_error", "passed"):
            for case in run.case_runs:
                if case.status.value == preferred and case.candidate_trace_id:
                    return case.candidate_trace_id
        for case in run.case_runs:
            if case.candidate_trace_id:
                return case.candidate_trace_id
        return None

    def first_judge_trace_id(self, run_id: str) -> str | None:
        run = self.store.get_run(run_id)
        if run is None:
            return None
        for case in run.case_runs:
            for result in case.results:
                if result.judge_trace_id and str(result.status.value) in {
                    "failed",
                    "evaluator_error",
                }:
                    return result.judge_trace_id
        for case in run.case_runs:
            for result in case.results:
                if result.judge_trace_id:
                    return result.judge_trace_id
        return None


def pretty_json(value: object) -> str:
    try:
        return json.dumps(value, indent=2, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)
