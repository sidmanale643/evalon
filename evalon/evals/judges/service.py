"""Rubric-based LLM judges with observable, bounded provider calls."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from evalon.common.json import sanitize
from evalon.evals.models import (
    EvaluationContext,
    EvaluationResult,
    EvaluatorDefinition,
    EvaluatorType,
)
from evalon.observe.client import EvalonClient
from evalon.observe.trace import Trace, TraceContext


@dataclass(frozen=True, slots=True)
class JudgeConfig:
    """Immutable configuration snapshot for one rubric judge."""

    name: str
    version: str
    provider: str
    model: str
    rubric: str
    included_context_fields: tuple[str, ...] = (
        "case_input",
        "candidate_output",
        "expected_output",
    )
    temperature: float = 0.0
    timeout_seconds: float | None = None
    base_url: str | None = None
    max_retries: int = 2
    retry_delay_seconds: float = 0.25
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.provider not in {"openai", "openrouter", "anthropic"}:
            raise ValueError("Judge provider must be openai, openrouter, or anthropic")
        for name, value in (
            ("name", self.name),
            ("version", self.version),
            ("model", self.model),
            ("rubric", self.rubric),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"JudgeConfig.{name} must be a non-empty string")
        if not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError("Judge max_retries must be a non-negative integer")
        if self.retry_delay_seconds < 0:
            raise ValueError("Judge retry_delay_seconds must be non-negative")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("Judge timeout_seconds must be positive when provided")
        if self.base_url is not None and (
            not isinstance(self.base_url, str) or not self.base_url.strip()
        ):
            raise ValueError("Judge base_url must be a non-empty string when provided")
        if not self.included_context_fields:
            raise ValueError("Judge included_context_fields must not be empty")

    @classmethod
    def from_definition(cls, definition: EvaluatorDefinition) -> JudgeConfig:
        if definition.evaluator_type is not EvaluatorType.LLM_JUDGE:
            raise ValueError("JudgeConfig requires an LLM judge evaluator definition")
        config = dict(definition.configuration)
        return cls(
            name=config.get("name", definition.name),
            version=config.get("version", definition.version),
            provider=config["provider"],
            model=config["model"],
            rubric=config["rubric"],
            included_context_fields=tuple(
                config.get(
                    "included_context_fields",
                    ("case_input", "candidate_output", "expected_output"),
                )
            ),
            temperature=float(config.get("temperature", 0.0)),
            timeout_seconds=config.get("timeout_seconds"),
            base_url=config.get("base_url"),
            max_retries=int(config.get("max_retries", 2)),
            retry_delay_seconds=float(config.get("retry_delay_seconds", 0.25)),
            metadata=config.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return sanitize(
            {
                "name": self.name,
                "version": self.version,
                "provider": self.provider,
                "model": self.model,
                "rubric": self.rubric,
                "included_context_fields": list(self.included_context_fields),
                "temperature": self.temperature,
                "timeout_seconds": self.timeout_seconds,
                "base_url": self.base_url,
                "max_retries": self.max_retries,
                "retry_delay_seconds": self.retry_delay_seconds,
                "metadata": self.metadata,
            }
        )


def _context_payload(context: EvaluationContext, config: JudgeConfig) -> dict[str, Any]:
    allowed = set(config.included_context_fields)
    values = {
        "case_id": context.case_id,
        "case_input": context.case_input,
        "candidate_output": context.candidate_output,
        "expected_output": context.expected_output,
        "reference_output": context.reference_output,
        "case_metadata": context.case_metadata,
        "candidate_trace": context.candidate_trace,
        "spans": context.spans,
        "tool_calls": context.tool_calls,
        "events": context.events,
        "metrics": context.metrics,
    }
    return {name: sanitize(value) for name, value in values.items() if name in allowed}


def _prompt(context: EvaluationContext, config: JudgeConfig) -> tuple[str, str]:
    system = (
        "You are an evaluation judge. Apply the rubric exactly. Return only a JSON object "
        "with passed (boolean), reason (non-empty string), and evidence (array). "
        "Do not include markdown, a score or rating, or any keys beyond those three.\n\n"
        "RUBRIC / PASS CRITERIA:\n"
        + config.rubric
    )
    user = json.dumps(
        {"evaluation_context": _context_payload(context, config)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return system, user


def _uses_jev(config: JudgeConfig) -> bool:
    model = config.model.removeprefix("~")
    return config.provider == "openrouter" and model.startswith("typesafe/jev-")


def _jev_request(
    context: EvaluationContext, config: JudgeConfig
) -> dict[str, Any]:
    return {
        "model": config.model,
        "state": _context_payload(context, config),
        "questions": {
            "passed": {
                "type": "noul",
                "instructions": {
                    "question": (
                        "Does `candidate_output` satisfy every material requirement "
                        "in `rubric`, given the other supplied evaluation state?"
                    ),
                    "rubric": config.rubric,
                },
                "criteria": {
                    "true": "All material rubric requirements are satisfied.",
                    "false": (
                        "One or more material rubric requirements are not satisfied."
                    ),
                },
            }
        },
    }


def _get(value: Any, name: str, default: Any = None) -> Any:
    return (
        value.get(name, default)
        if isinstance(value, dict)
        else getattr(value, name, default)
    )


def _response_text(response: Any) -> str | None:
    output_text = _get(response, "output_text")
    if isinstance(output_text, str):
        return output_text
    choices = _get(response, "choices")
    if choices:
        message = _get(choices[0], "message")
        content = _get(message, "content")
        if isinstance(content, str):
            return content
    content = _get(response, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [_get(item, "text") for item in content]
        text = "".join(part for part in parts if isinstance(part, str))
        return text or None
    return None


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    status = getattr(exc, "status_code", getattr(exc, "status", None))
    return isinstance(status, int) and (
        status == 429 or status >= 500 or status in {408, 409}
    )


async def _await_maybe(value: Any, timeout: float | None) -> Any:
    if inspect.isawaitable(value):
        return await asyncio.wait_for(value, timeout) if timeout else await value
    return value


def _provider_client(
    config: JudgeConfig, evalon_client: EvalonClient | None, client: Any | None
) -> Any:
    owner = evalon_client
    if owner is None:
        raise ValueError(
            "run_judge requires an EvalonClient so judge traces are observable"
        )
    if config.provider == "openai":
        if client is not None:
            return owner.openai(client)
        return (
            owner.openai(base_url=config.base_url)
            if config.base_url
            else owner.openai()
        )
    if config.provider == "openrouter":
        if _uses_jev(config):
            kwargs = {"base_url": config.base_url} if config.base_url else {}
            return owner.openrouter_decisions(client, **kwargs)
        return owner.openrouter(client)
    return owner.anthropic(client)


def _call_provider(
    provider: Any,
    config: JudgeConfig,
    system: str | None,
    user: str | None,
    jev_request: dict[str, Any] | None,
) -> Any:
    if jev_request is not None:
        return provider.create(**jev_request)
    if system is None or user is None:
        raise ValueError("Text judge request requires system and user prompts")
    if config.provider == "anthropic":
        return provider.messages.create(
            model=config.model,
            max_tokens=1024,
            temperature=config.temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
    return provider.chat.completions.create(
        model=config.model,
        temperature=config.temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )


def _jev_judgment(response: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    answers = _get(response, "answers")
    if not isinstance(answers, dict):
        raise TypeError("Jev response must contain an answers object")
    answer = answers.get("passed")
    if not isinstance(answer, dict) or answer.get("type") != "noul":
        raise ValueError("Jev response must contain a passed Noul answer")
    probability = answer.get("noul")
    if (
        isinstance(probability, bool)
        or not isinstance(probability, int | float)
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Jev passed probability must be a number from 0 to 1")
    probability = float(probability)
    passed = probability >= 0.5
    judgment = {
        "passed": passed,
        "reason": (
            f"Jev pass probability {probability:.6f} "
            f"{'met' if passed else 'did not meet'} the 0.5 decision boundary"
        ),
        "evidence": [],
    }
    provider_judgment = {
        "model": _get(response, "model"),
        "answer": sanitize(answer),
    }
    return judgment, provider_judgment


def _validate_judgment(text: str, config: JudgeConfig | None = None) -> dict[str, Any]:
    """Validate the deliberately binary LLM judge response contract.

    ``config`` remains an optional compatibility argument for callers that used
    the earlier scored contract; it has no bearing on binary validation.
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Judge returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict) or set(value) != {"passed", "reason", "evidence"}:
        raise ValueError(
            "Judge output must contain exactly passed, reason, and evidence"
        )
    if not isinstance(value["passed"], bool):
        raise TypeError("Judge passed must be a boolean")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise TypeError("Judge reason must be a non-empty string")
    if not isinstance(value["evidence"], list):
        raise TypeError("Judge evidence must be an array")
    return value


def _judge_definition_id(definition: EvaluatorDefinition) -> str | None:
    config = definition.configuration if isinstance(definition.configuration, dict) else {}
    value = config.get("judge_definition_id")
    if isinstance(value, str) and value.strip():
        return value
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        nested = metadata.get("judge_definition_id")
        if isinstance(nested, str) and nested.strip():
            return nested
    return None


def _error(
    definition: EvaluatorDefinition,
    config: JudgeConfig,
    trace: Trace,
    exc: BaseException,
    duration_ms: float,
) -> EvaluationResult:
    return EvaluationResult(
        evaluator_id=definition.id,
        judge_definition_id=_judge_definition_id(definition),
        evaluator_name=definition.name,
        evaluator_version=definition.version,
        evaluator_type=EvaluatorType.LLM_JUDGE,
        required=definition.required,
        label="evaluator_error",
        reason="Judge evaluation failed",
        evaluator_error={"type": type(exc).__name__, "message": str(exc)},
        metadata={
            "judge": config.to_dict(),
            "judge_definition_id": _judge_definition_id(definition),
        },
        judge_trace_id=trace.id,
        duration_ms=duration_ms,
        cost_usd=float(trace.metrics.get("cost_usd", 0)),
        input_tokens=int(trace.metrics.get("input_tokens", 0)),
        output_tokens=int(trace.metrics.get("output_tokens", 0)),
    )


async def run_judge(
    definition: EvaluatorDefinition,
    context: EvaluationContext,
    *,
    config: JudgeConfig | None = None,
    evalon_client: EvalonClient | None = None,
    client: Any | None = None,
) -> EvaluationResult:
    """Run one judge; provider and response failures become evaluator-error results."""
    if definition.evaluator_type is not EvaluatorType.LLM_JUDGE:
        raise ValueError("run_judge requires an LLM judge evaluator definition")
    config = config or JudgeConfig.from_definition(definition)
    jev_request = _jev_request(context, config) if _uses_jev(config) else None
    system, user = (None, None) if jev_request else _prompt(context, config)
    trace_input = (
        {"provider": "openrouter", "operation": "decisions", **jev_request}
        if jev_request
        else {"system": system, "input": user}
    )
    trace = Trace(
        project=evalon_client.project if evalon_client else "evalon",
        name=f"judge:{config.name}",
        input=trace_input,
        metadata={
            **(evalon_client.metadata if evalon_client else {}),
            "evalon.evaluation": "judge",
            "evaluator_id": definition.id,
            "candidate_trace_id": (context.candidate_trace or {}).get("id"),
            "judge": config.to_dict(),
        },
        storage=evalon_client.storage if evalon_client else None,
    )
    started = perf_counter()
    provider_judgment: dict[str, Any] | None = None
    try:
        provider = _provider_client(config, evalon_client, client)
        with TraceContext(trace):
            for attempt in range(config.max_retries + 1):
                try:
                    response = await _await_maybe(
                        _call_provider(
                            provider,
                            config,
                            system,
                            user,
                            jev_request,
                        ),
                        config.timeout_seconds,
                    )
                    if jev_request is not None:
                        judgment, provider_judgment = _jev_judgment(response)
                    else:
                        text = _response_text(response)
                        if text is None:
                            raise ValueError(
                                "Judge provider response did not contain text"
                            )
                        judgment = _validate_judgment(text, config)
                    trace.record_output(
                        {
                            **judgment,
                            **(
                                {"provider_judgment": provider_judgment}
                                if provider_judgment is not None
                                else {}
                            ),
                        }
                    )
                    break
                except Exception as exc:
                    if attempt == config.max_retries or not _transient(exc):
                        raise
                    trace.record_event(
                        "judge.retry", {"attempt": attempt + 1, "error": str(exc)}
                    )
                    await asyncio.sleep(config.retry_delay_seconds * (2**attempt))
    except Exception as exc:  # noqa: BLE001 - judge failures are evaluator results
        return _error(
            definition, config, trace, exc, round((perf_counter() - started) * 1000, 3)
        )
    return EvaluationResult(
        evaluator_id=definition.id,
        judge_definition_id=_judge_definition_id(definition),
        evaluator_name=definition.name,
        evaluator_version=definition.version,
        evaluator_type=EvaluatorType.LLM_JUDGE,
        required=definition.required,
        passed=judgment["passed"],
        label="llm_judge",
        reason=judgment["reason"],
        evidence=sanitize(judgment["evidence"]),
        metadata={
            "judge": config.to_dict(),
            "judge_definition_id": _judge_definition_id(definition),
            **(
                {"provider_judgment": provider_judgment}
                if provider_judgment is not None
                else {}
            ),
        },
        judge_trace_id=trace.id,
        duration_ms=round((perf_counter() - started) * 1000, 3),
        cost_usd=float(trace.metrics.get("cost_usd", 0)),
        input_tokens=int(trace.metrics.get("input_tokens", 0)),
        output_tokens=int(trace.metrics.get("output_tokens", 0)),
    )


async def test_judge(
    definition: EvaluatorDefinition,
    *,
    case_input: Any,
    candidate_output: Any,
    expected_output: Any = None,
    config: JudgeConfig | None = None,
    evalon_client: EvalonClient | None = None,
    client: Any | None = None,
) -> EvaluationResult:
    """Evaluate supplied values without loading or running a dataset."""
    return await run_judge(
        definition,
        EvaluationContext(
            case_input=case_input,
            candidate_output=candidate_output,
            expected_output=expected_output,
        ),
        config=config,
        evalon_client=evalon_client,
        client=client,
    )


execute_judge = run_judge
