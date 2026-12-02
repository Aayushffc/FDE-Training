import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Literal

from langgraph.types import interrupt

from app.core.exceptions import (
    LLMProviderError,
    StructuredOutputValidationError,
    _redact_secrets,
)
from app.modules.agents.adapters.retrieval_adapter import RetrievalAdapter
from app.modules.agents.config import AgentConfig, default_agent_config
from app.modules.agents.state import AgentState
from app.modules.agents.tools import (
    AVAILABLE_TOOLS,
    dispatch_tool_call_async,
    get_tool_metadata,
    parse_raw_arguments,
    redact_sensitive_arguments,
    tool_requires_approval,
)

logger = logging.getLogger(__name__)

LLMCaller = Callable[
    [list[dict[str, Any]], list[dict[str, Any]]],
    Awaitable[dict[str, Any]],
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_trace_event(
    state: AgentState,
    *,
    node: str,
    status: str,
    duration_ms: float = 0.0,
    tool_call_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Create a consistent execution trace event across all graph nodes."""
    event: dict[str, Any] = {
        "task_id": state.get("task_id", ""),
        "node": node,
        "status": status,
        "timestamp": _utc_now(),
        "duration_ms": round(duration_ms, 2),
    }
    if tool_call_id is not None:
        event["tool_call_id"] = tool_call_id
    event.update(extra)
    return event


def _safe_redacted_args(raw_args: Any) -> dict[str, Any]:
    """Parse tool arguments defensively for audit logging without raising on malformed JSON."""
    if isinstance(raw_args, dict):
        return redact_sensitive_arguments(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return redact_sensitive_arguments(parsed)
        except Exception:
            return {"raw_arguments": "[UNPARSEABLE_JSON]"}
    return {}


def _upsert_tool_execution(
    executions: list[dict[str, Any]],
    tool_call_id: str,
    updates: dict[str, Any],
) -> list[dict[str, Any]]:
    """Update an existing ToolExecutionRecord in place by tool_call_id, or append if absent."""
    updated_list = [dict(item) for item in executions]
    for item in updated_list:
        if item.get("tool_call_id") == tool_call_id:
            item.update(updates)
            return updated_list
    updated_list.append({"tool_call_id": tool_call_id, **updates})
    return updated_list


def _trim_task_messages(
    messages: list[dict[str, Any]],
    max_messages: int,
) -> list[dict[str, Any]]:
    """
    Bound task-level message history while preserving the system prompt, initial user
    request, and assistant-tool_call / tool-response group integrity.
    """
    if max_messages <= 2 or len(messages) <= max_messages:
        return list(messages)

    head = messages[:2]
    tail = messages[2:]

    groups: list[list[dict[str, Any]]] = []
    for msg in tail:
        if msg.get("role") == "tool" and groups:
            groups[-1].append(msg)
        else:
            groups.append([msg])

    budget = max_messages - len(head)
    selected_groups: list[list[dict[str, Any]]] = []
    used = 0
    for group in reversed(groups):
        if used + len(group) > budget and selected_groups:
            break
        selected_groups.append(group)
        used += len(group)

    flattened: list[dict[str, Any]] = []
    for group in reversed(selected_groups):
        flattened.extend(group)
    return head + flattened


def normalize_openai_chat_completion(
    response: Any,
    fallback_model: str = "",
) -> dict[str, Any]:
    """
    Normalize an OpenAI/Groq chat completion response (or test mock) into plain dicts.
    Validates choices, message, and tool-call structure defensively.
    """
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("Provider response is missing 'choices'.")

    msg = getattr(choices[0], "message", None)
    if msg is None:
        raise ValueError("Provider response choice is missing 'message'.")

    raw_tool_calls = getattr(msg, "tool_calls", None) or []
    normalized_calls: list[dict[str, Any]] = []

    for idx, call in enumerate(raw_tool_calls):
        if isinstance(call, dict):
            fn = call.get("function")
            if not isinstance(fn, dict):
                raise ValueError(f"Tool call at index {idx} has missing or invalid 'function' dict.")
            call_id = call.get("id")
            fn_name = fn.get("name")
            raw_args = fn.get("arguments")
        else:
            fn = getattr(call, "function", None)
            if fn is None:
                raise ValueError(f"Tool call at index {idx} is missing 'function'.")
            call_id = getattr(call, "id", None)
            fn_name = getattr(fn, "name", None)
            raw_args = getattr(fn, "arguments", None)

        if not call_id or not isinstance(call_id, str):
            raise ValueError(f"Tool call at index {idx} is missing a valid 'id'.")
        if not fn_name or not isinstance(fn_name, str):
            raise ValueError(f"Tool call '{call_id}' is missing a valid function 'name'.")
        if raw_args is None or not isinstance(raw_args, (str, dict)):
            raise ValueError(
                f"Tool call '{call_id}' ({fn_name}) has missing or invalid 'arguments'."
            )

        normalized_calls.append(
            {
                "id": call_id,
                "name": fn_name,
                "arguments": raw_args,
            }
        )

    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0 if usage else 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0 if usage else 0

    return {
        "model": getattr(response, "model", None) or fallback_model,
        "content": getattr(msg, "content", None),
        "tool_calls": normalized_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def make_llm_node(
    llm_caller: LLMCaller,
    tools: list[dict[str, Any]] | None = None,
    config: AgentConfig | None = None,
):
    """Create the LangGraph LLM reasoning node for a single turn with safe error handling."""
    declared_tools = tools if tools is not None else AVAILABLE_TOOLS
    cfg = config or default_agent_config

    async def llm_node(state: AgentState) -> dict[str, Any]:
        started_at = perf_counter()
        bounded_messages = _trim_task_messages(
            state["messages"],
            max_messages=cfg.max_history_messages,
        )

        try:
            result = await llm_caller(bounded_messages, declared_tools)
        except LLMProviderError as exc:
            duration_ms = (perf_counter() - started_at) * 1000
            safe_detail = _redact_secrets(exc.message)
            logger.warning(
                "LLM provider failure during task %s (status=%s): %s",
                state.get("task_id"),
                exc.status_code,
                safe_detail,
            )
            safe_msg = (
                "The AI language service is temporarily unavailable or rate-limited. "
                "Please try again shortly."
            )
            return {
                "messages": [*state["messages"], {"role": "assistant", "content": safe_msg}],
                "tool_calls": [],
                "execution_status": "failed",
                "errors": [*state.get("errors", []), f"LLM provider error: {safe_detail}"],
                "final_result": safe_msg,
                "trace": [
                    *state.get("trace", []),
                    _build_trace_event(
                        state,
                        node="llm_node",
                        status="error",
                        duration_ms=duration_ms,
                        error_code=exc.error_code,
                        status_code=exc.status_code,
                    ),
                ],
            }
        except ValueError as exc:
            duration_ms = (perf_counter() - started_at) * 1000
            logger.warning("Malformed LLM response during task %s: %s", state.get("task_id"), exc)
            safe_msg = (
                "I received an invalid response from the language model and could not complete your request."
            )
            return {
                "messages": [*state["messages"], {"role": "assistant", "content": safe_msg}],
                "tool_calls": [],
                "execution_status": "failed",
                "errors": [*state.get("errors", []), f"LLM normalization failed: {exc}"],
                "final_result": safe_msg,
                "trace": [
                    *state.get("trace", []),
                    _build_trace_event(
                        state,
                        node="llm_node",
                        status="error",
                        duration_ms=duration_ms,
                        error_code="INVALID_LLM_RESPONSE",
                    ),
                ],
            }
        except Exception:
            duration_ms = (perf_counter() - started_at) * 1000
            logger.exception("Unexpected error during llm_node (task=%s)", state.get("task_id"))
            safe_msg = "An unexpected error occurred while processing your request."
            return {
                "messages": [*state["messages"], {"role": "assistant", "content": safe_msg}],
                "tool_calls": [],
                "execution_status": "failed",
                "errors": [*state.get("errors", []), "Unexpected LLM execution failure."],
                "final_result": safe_msg,
                "trace": [
                    *state.get("trace", []),
                    _build_trace_event(
                        state,
                        node="llm_node",
                        status="error",
                        duration_ms=duration_ms,
                        error_code="LLM_EXECUTION_FAILED",
                    ),
                ],
            }

        duration_ms = (perf_counter() - started_at) * 1000
        content = result.get("content")
        requested_calls = result.get("tool_calls") or []
        model_name = result.get("model") or state.get("model", "")
        in_tok = int(result.get("prompt_tokens") or 0)
        out_tok = int(result.get("completion_tokens") or 0)

        tool_executions = list(state.get("tool_executions", []))

        if requested_calls:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": content or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": (
                                tc["arguments"]
                                if isinstance(tc["arguments"], str)
                                else json.dumps(tc["arguments"])
                            ),
                        },
                    }
                    for tc in requested_calls
                ],
            }
            for tc in requested_calls:
                requires_approval = tool_requires_approval(tc["name"])
                tool_executions = _upsert_tool_execution(
                    tool_executions,
                    tc["id"],
                    {
                        "task_id": state.get("task_id"),
                        "user_request": state.get("user_request"),
                        "tool_name": tc["name"],
                        "arguments": _safe_redacted_args(tc.get("arguments", {})),
                        "status": "pending",
                        "started_at": None,
                        "completed_at": None,
                        "timestamp": _utc_now(),
                        "execution_latency_ms": None,
                        "approval_required": requires_approval,
                        "approval_status": "pending" if requires_approval else "not_required",
                        "tool_result": None,
                        "error": None,
                    },
                )
            next_status = "running"
            final_result = state.get("final_result")
            trace_status = "tool_calls_requested"
        else:
            assistant_msg = {
                "role": "assistant",
                "content": content or "",
            }
            next_status = "completed"
            final_result = content or ""
            trace_status = "completed"

        trace_entry = _build_trace_event(
            state,
            node="llm_node",
            status=trace_status,
            duration_ms=duration_ms,
            model=model_name,
            requested_tools=[tc["name"] for tc in requested_calls],
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
        )

        return {
            "model": model_name,
            "messages": [*state["messages"], assistant_msg],
            "tool_calls": requested_calls,
            "tool_executions": tool_executions,
            "pending_approval": None,
            "execution_status": next_status,
            "final_result": final_result,
            "prompt_tokens": state.get("prompt_tokens", 0) + in_tok,
            "completion_tokens": state.get("completion_tokens", 0) + out_tok,
            "trace": [*state.get("trace", []), trace_entry],
        }

    return llm_node


def _safe_tool_error(code: str, message: str) -> dict[str, Any]:
    return {
        "error": True,
        "code": code,
        "message": message,
    }


_APPROVE_STRINGS = frozenset({"approve", "approved", "yes", "y", "true", "ok"})
_REJECT_STRINGS = frozenset({"reject", "rejected", "deny", "denied", "no", "n", "false"})


def _validate_approval_decision(raw_decision: Any) -> tuple[bool, str | None]:
    """Validate backend human-approval resume payload; fail-closed on invalid input."""
    if isinstance(raw_decision, bool):
        return raw_decision, None if raw_decision else "Rejected by human reviewer."

    if isinstance(raw_decision, str):
        stripped = raw_decision.strip()
        if not stripped:
            return False, "Invalid or missing approval decision; rejected by backend policy."
        if stripped[0] in ("{", "[") or stripped.lower() in ("true", "false"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, (bool, dict)):
                return _validate_approval_decision(parsed)
        norm = stripped.lower()
        if norm in _APPROVE_STRINGS:
            return True, None
        if norm in _REJECT_STRINGS:
            return False, "Rejected by human reviewer."
        return False, "Invalid or missing approval decision; rejected by backend policy."

    if isinstance(raw_decision, dict):
        reason = raw_decision.get("reason")
        reason_str = str(reason).strip() if reason is not None else None
        if isinstance(raw_decision.get("approved"), bool):
            approved = raw_decision["approved"]
            if not approved and not reason_str:
                reason_str = "Rejected by human reviewer."
            return approved, reason_str
        decision_str = raw_decision.get("decision")
        if isinstance(decision_str, str):
            norm = decision_str.strip().lower()
            if norm in ("approved", "approve"):
                return True, reason_str
            if norm in ("rejected", "reject", "denied", "deny"):
                return False, reason_str or "Rejected by human reviewer."

    return False, "Invalid or missing approval decision; rejected by backend policy."


def approval_node(state: AgentState) -> dict[str, Any]:
    """
    Pause graph execution before sensitive tool calls using LangGraph interrupt(),
    validate the human decision on resume, and update the audit trail.
    """
    pending_calls = state.get("tool_calls") or []
    approval_decisions = dict(state.get("approval_decisions") or {})
    tool_executions = list(state.get("tool_executions") or [])
    messages = list(state["messages"])
    trace = list(state.get("trace") or [])
    errors = list(state.get("errors") or [])

    sensitive_calls = [
        tc
        for tc in pending_calls
        if tool_requires_approval(tc["name"]) and tc["id"] not in approval_decisions
    ]
    if not sensitive_calls:
        return {"pending_approval": None}

    approval_payload = {
        "type": "tool_approval_required",
        "task_id": state.get("task_id", ""),
        "actions": [
            {
                "tool_call_id": tc["id"],
                "tool_name": tc["name"],
                "arguments": _safe_redacted_args(tc.get("arguments", {})),
                "reason": get_tool_metadata(tc["name"]).sensitive_reason,
            }
            for tc in sensitive_calls
        ],
        "instructions": (
            "Review the proposed sensitive tool action(s). "
            "Resume with 'approve' / 'yes' (or '{\"approved\": true}') to approve, "
            "or 'reject' / 'no' (or '{\"approved\": false}') to reject."
        ),
    }

    raw_decision = interrupt(approval_payload)
    approved, reason = _validate_approval_decision(raw_decision)
    decided_at = _utc_now()

    if approved:
        for tc in sensitive_calls:
            approval_decisions[tc["id"]] = {
                "approved": True,
                "reason": reason,
                "decided_at": decided_at,
            }
            tool_executions = _upsert_tool_execution(
                tool_executions,
                tc["id"],
                {"approval_status": "approved", "timestamp": decided_at},
            )
            trace.append(
                _build_trace_event(
                    state,
                    node="approval_node",
                    status="approved",
                    tool_call_id=tc["id"],
                    tool_name=tc["name"],
                )
            )
        return {
            "approval_decisions": approval_decisions,
            "pending_approval": None,
            "tool_executions": tool_executions,
            "trace": trace,
        }

    # Rejected: skip execution, record rejection in audit trail & messages.
    rejected_ids: set[str] = set()
    rejection_reason = reason or "Rejected by human reviewer."
    for tc in sensitive_calls:
        call_id = tc["id"]
        rejected_ids.add(call_id)
        approval_decisions[call_id] = {
            "approved": False,
            "reason": rejection_reason,
            "decided_at": decided_at,
        }
        rejected_payload = {
            "rejected": True,
            "code": "APPROVAL_REJECTED",
            "message": (
                f"Action '{tc['name']}' was rejected by a human reviewer and was not executed."
            ),
            "reason": rejection_reason,
        }
        tool_executions = _upsert_tool_execution(
            tool_executions,
            call_id,
            {
                "status": "rejected",
                "approval_status": "rejected",
                "completed_at": decided_at,
                "timestamp": decided_at,
                "execution_latency_ms": 0.0,
                "tool_result": rejected_payload,
                "error": rejection_reason,
            },
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(rejected_payload),
            }
        )
        trace.append(
            _build_trace_event(
                state,
                node="approval_node",
                status="rejected",
                tool_call_id=call_id,
                tool_name=tc["name"],
            )
        )

    remaining_calls = [tc for tc in pending_calls if tc["id"] not in rejected_ids]
    return {
        "messages": messages,
        "tool_calls": remaining_calls,
        "approval_decisions": approval_decisions,
        "pending_approval": None,
        "tool_executions": tool_executions,
        "errors": errors,
        "trace": trace,
    }


def make_tool_node(
    retrieval_adapter: RetrievalAdapter | None = None,
    config: AgentConfig | None = None,
):
    """Create the async LangGraph tool execution node with audit tracking and safety guards."""
    cfg = config or default_agent_config

    async def tool_node(state: AgentState) -> dict[str, Any]:
        pending_calls = state.get("tool_calls") or []
        approval_decisions = state.get("approval_decisions") or {}
        messages = list(state["messages"])
        tool_results = list(state.get("tool_results", []))
        tool_executions = list(state.get("tool_executions", []))
        errors = list(state.get("errors", []))
        trace = list(state.get("trace", []))
        tool_call_count = state.get("tool_call_count", 0)
        max_tool_calls = state.get("max_tool_calls", cfg.max_tool_calls)

        for call in pending_calls:
            call_id = call["id"]
            fn_name = call["name"]
            raw_args = call.get("arguments", "{}")
            requires_approval = tool_requires_approval(fn_name)
            redacted_args = _safe_redacted_args(raw_args)

            # Defense-in-depth: never execute a sensitive tool without backend approval.
            if requires_approval and not (
                approval_decisions.get(call_id, {}).get("approved") is True
            ):
                denied_at = _utc_now()
                deny_msg = f"Sensitive tool '{fn_name}' blocked: missing backend approval."
                errors.append(deny_msg)
                safe_payload = _safe_tool_error(
                    "APPROVAL_REQUIRED",
                    "This sensitive action requires human approval before execution.",
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(safe_payload),
                    }
                )
                tool_executions = _upsert_tool_execution(
                    tool_executions,
                    call_id,
                    {
                        "tool_name": fn_name,
                        "arguments": redacted_args,
                        "status": "rejected",
                        "completed_at": denied_at,
                        "execution_latency_ms": 0.0,
                        "approval_required": True,
                        "approval_status": "rejected",
                        "error": deny_msg,
                    },
                )
                trace.append(
                    _build_trace_event(
                        state,
                        node="tool_node",
                        status="rejected_unapproved",
                        tool_call_id=call_id,
                        tool_name=fn_name,
                    )
                )
                continue

            if tool_call_count >= max_tool_calls:
                limit_at = _utc_now()
                limit_msg = (
                    f"Maximum tool-call limit ({max_tool_calls}) reached before executing '{fn_name}'."
                )
                errors.append(limit_msg)
                safe_payload = _safe_tool_error(
                    "TOOL_CALL_LIMIT_REACHED",
                    "Maximum tool-call limit reached for this request.",
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(safe_payload),
                    }
                )
                tool_executions = _upsert_tool_execution(
                    tool_executions,
                    call_id,
                    {
                        "tool_name": fn_name,
                        "arguments": redacted_args,
                        "status": "failed",
                        "completed_at": limit_at,
                        "execution_latency_ms": 0.0,
                        "approval_required": requires_approval,
                        "approval_status": (
                            "approved" if requires_approval else "not_required"
                        ),
                        "error": limit_msg,
                    },
                )
                trace.append(
                    _build_trace_event(
                        state,
                        node="tool_node",
                        status="skipped_limit_reached",
                        tool_call_id=call_id,
                        tool_name=fn_name,
                    )
                )
                continue

            step_start = perf_counter()
            started_at = _utc_now()
            parsed_args: dict[str, Any] = {}
            exec_status = "failed"
            trace_status = "error"
            safe_err: str | None = None

            try:
                parsed_args = parse_raw_arguments(fn_name, raw_args)
                redacted_args = redact_sensitive_arguments(parsed_args)
                result_dict, exec_latency = await asyncio.wait_for(
                    dispatch_tool_call_async(
                        fn_name,
                        parsed_args,
                        retrieval_adapter=retrieval_adapter,
                        agent_config=cfg,
                    ),
                    timeout=cfg.tool_timeout_seconds,
                )
                exec_status = "completed"
                trace_status = "success"
            except StructuredOutputValidationError as exc:
                logger.warning(
                    "Tool argument validation failed (task=%s, tool=%s): %s",
                    state.get("task_id"),
                    fn_name,
                    exc,
                )
                safe_err = f"Tool '{fn_name}' validation failed: {_redact_secrets(exc.message)}"
                errors.append(safe_err)
                result_dict = _safe_tool_error(
                    "INVALID_TOOL_ARGUMENTS",
                    f"Invalid arguments for '{fn_name}'. Please verify required parameters and try again.",
                )
                exec_latency = round((perf_counter() - step_start) * 1000, 2)
            except TimeoutError:
                logger.warning(
                    "Tool timed out after %.1fs (task=%s, tool=%s)",
                    cfg.tool_timeout_seconds,
                    state.get("task_id"),
                    fn_name,
                )
                safe_err = f"Tool '{fn_name}' timed out after {cfg.tool_timeout_seconds}s."
                errors.append(safe_err)
                result_dict = _safe_tool_error(
                    "TOOL_TIMEOUT",
                    "The requested tool timed out before completing.",
                )
                exec_latency = round((perf_counter() - step_start) * 1000, 2)
            except ValueError as exc:
                logger.warning(
                    "Unknown or unsupported tool requested (task=%s, tool=%s): %s",
                    state.get("task_id"),
                    fn_name,
                    exc,
                )
                safe_err = f"Tool '{fn_name}' rejected: {exc}"
                errors.append(safe_err)
                result_dict = _safe_tool_error(
                    "UNKNOWN_TOOL",
                    "The requested tool is not available.",
                )
                exec_latency = round((perf_counter() - step_start) * 1000, 2)
            except Exception:
                logger.exception(
                    "Unexpected failure executing tool '%s' (task=%s)",
                    fn_name,
                    state.get("task_id"),
                )
                if fn_name == "search_knowledge":
                    safe_err = "Knowledge base retrieval is currently unavailable."
                    result_dict = _safe_tool_error("RETRIEVAL_UNAVAILABLE", safe_err)
                else:
                    safe_err = f"Tool '{fn_name}' execution failed unexpectedly."
                    result_dict = _safe_tool_error(
                        "TOOL_EXECUTION_FAILED",
                        "The requested operation could not be completed.",
                    )
                errors.append(safe_err)
                exec_latency = round((perf_counter() - step_start) * 1000, 2)

            completed_at = _utc_now()
            tool_call_count += 1
            tool_results.append(
                {
                    "tool_call_id": call_id,
                    "tool_name": fn_name,
                    "arguments": redacted_args,
                    "result": result_dict,
                    "execution_latency_ms": exec_latency,
                }
            )
            tool_executions = _upsert_tool_execution(
                tool_executions,
                call_id,
                {
                    "task_id": state.get("task_id"),
                    "user_request": state.get("user_request"),
                    "tool_name": fn_name,
                    "arguments": redacted_args,
                    "status": exec_status,
                    "started_at": started_at,
                    "completed_at": completed_at,
                    "timestamp": completed_at,
                    "execution_latency_ms": exec_latency,
                    "approval_required": requires_approval,
                    "approval_status": "approved" if requires_approval else "not_required",
                    "tool_result": result_dict,
                    "error": safe_err,
                },
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(result_dict),
                }
            )
            trace.append(
                _build_trace_event(
                    state,
                    node="tool_node",
                    status=trace_status,
                    duration_ms=exec_latency,
                    tool_call_id=call_id,
                    tool_name=fn_name,
                )
            )

        return {
            "messages": messages,
            "tool_calls": [],
            "tool_results": tool_results,
            "tool_executions": tool_executions,
            "tool_call_count": tool_call_count,
            "errors": errors,
            "trace": trace,
        }

    return tool_node


def limit_reached_node(state: AgentState) -> dict[str, Any]:
    """Terminate safely when the graph hits the configured maximum tool-call limit."""
    max_calls = state.get("max_tool_calls", 5)
    err_msg = (
        f"Execution stopped safely after reaching the maximum limit of {max_calls} tool calls."
    )
    fallback_text = (
        state.get("final_result")
        or "I reached the maximum tool execution limit before completing all requested steps. Please narrow your request."
    )

    messages = list(state["messages"])
    last_msg = messages[-1] if messages else None
    if not (
        last_msg
        and last_msg.get("role") == "assistant"
        and last_msg.get("content") == fallback_text
        and not last_msg.get("tool_calls")
    ):
        messages.append({"role": "assistant", "content": fallback_text})

    return {
        "messages": messages,
        "tool_calls": [],
        "execution_status": "limit_reached",
        "errors": [*state.get("errors", []), err_msg],
        "final_result": fallback_text,
        "trace": [
            *state.get("trace", []),
            _build_trace_event(
                state,
                node="limit_reached_node",
                status="limit_reached",
                tool_call_count=state.get("tool_call_count", 0),
            ),
        ],
    }


def should_continue(
    state: AgentState,
) -> Literal["approval_node", "tool_node", "limit_reached", "__end__"]:
    """Route after llm_node: stop on failure/final text, enforce cap, gate sensitive tools, or execute."""
    if state.get("execution_status") == "failed":
        return "__end__"
    pending_calls = state.get("tool_calls") or []
    if not pending_calls:
        return "__end__"
    if state.get("tool_call_count", 0) >= state.get("max_tool_calls", 5):
        return "limit_reached"
    approval_decisions = state.get("approval_decisions") or {}
    if any(
        tool_requires_approval(tc["name"]) and tc["id"] not in approval_decisions
        for tc in pending_calls
    ):
        return "approval_node"
    return "tool_node"


def route_after_approval(state: AgentState) -> Literal["tool_node", "llm_node"]:
    """Route after approval_node: run remaining approved/non-sensitive tools, or return to LLM."""
    if state.get("tool_calls"):
        return "tool_node"
    return "llm_node"
