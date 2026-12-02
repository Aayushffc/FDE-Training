from typing import Any, TypedDict
from uuid import uuid4

from groq import AsyncGroq
from langgraph.graph import StateGraph
from openai import AsyncOpenAI

from app.core.config import settings
from app.core.exceptions import LLMProviderError
from app.infrastructure.llm_providers.registry import default_registry
from app.modules.agents.config import default_agent_config
from app.modules.agents.graph import wire_agent_workflow
from app.modules.agents.service import AgentToolService
from app.modules.agents.state import AgentState
from app.modules.prompts.service import default_prompt_service

_FALLBACK_SYSTEM_PROMPT = (
    "You are a helpful customer-support assistant. Use available tools to look up "
    "order status, search the knowledge base, or take actions before answering."
)


class StudioInput(TypedDict, total=False):
    """Minimal input schema exposed in LangGraph Studio UI (Chat & Graph modes)."""

    messages: list[Any]
    user_request: str
    provider: str


def _normalize_studio_message(msg: Any) -> dict[str, Any]:
    """Normalize LangChain BaseMessage or Studio dict messages into OpenAI-style dicts."""
    if isinstance(msg, dict):
        role = msg.get("role")
        if not role:
            msg_type = msg.get("type", "user")
            role = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}.get(
                msg_type, "user"
            )
        normalized = {"role": role, "content": msg.get("content", "")}
        if "tool_calls" in msg:
            normalized["tool_calls"] = msg["tool_calls"]
        if "tool_call_id" in msg:
            normalized["tool_call_id"] = msg["tool_call_id"]
        return normalized

    msg_type = getattr(msg, "type", "human")
    role = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}.get(
        msg_type, "user"
    )
    return {"role": role, "content": getattr(msg, "content", "")}


def _resolve_studio_system_prompt() -> str:
    try:
        return default_prompt_service.get_system_prompt("agent_order_support")
    except Exception:
        return _FALLBACK_SYSTEM_PROMPT


def prepare_studio_state(state: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize Studio partial inputs into a complete AgentState before llm_node.
    Supports both Graph mode (updating `user_request`) and Chat mode (appending to `messages`),
    both on brand-new threads and across multiple turns in the same Studio thread.
    """
    cfg = default_agent_config
    provider = state.get("provider") or cfg.default_provider
    system_prompt = state.get("system_prompt") or _resolve_studio_system_prompt()

    raw_messages = state.get("messages") or []
    messages = [_normalize_studio_message(m) for m in raw_messages]
    if not messages or messages[0].get("role") != "system":
        messages = [{"role": "system", "content": system_prompt}, *messages]

    incoming_request = (state.get("user_request") or "").strip()
    last_msg = messages[-1] if messages else None

    if last_msg and last_msg.get("role") == "user" and str(last_msg.get("content") or "").strip():
        user_request = str(last_msg["content"]).strip()
    elif incoming_request:
        user_request = incoming_request
        messages.append({"role": "user", "content": user_request})
    else:
        user_request = ""

    return {
        "task_id": state.get("task_id") or str(uuid4()),
        "user_request": user_request,
        "provider": provider,
        "model": state.get("model") or "",
        "system_prompt": system_prompt,
        "messages": messages,
        "tool_calls": [],
        "tool_results": state.get("tool_results") or [],
        "tool_executions": state.get("tool_executions") or [],
        "approval_decisions": state.get("approval_decisions") or {},
        "pending_approval": None,
        "tool_call_count": 0,
        "max_tool_calls": state.get("max_tool_calls") or cfg.max_tool_calls,
        "execution_status": "running",
        "errors": [],
        "final_result": None,
        "prompt_tokens": state.get("prompt_tokens") or 0,
        "completion_tokens": state.get("completion_tokens") or 0,
        "trace": state.get("trace") or [],
    }


def _make_studio_llm_caller(provider_name: str = default_agent_config.default_provider):
    async def studio_llm_caller(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        adapter = default_registry.get(provider_name)
        if adapter is None or provider_name not in default_agent_config.supported_providers:
            raise LLMProviderError(
                provider_name,
                f"Studio agent only supports {default_agent_config.supported_providers}.",
                status_code=400,
            )

        api_key = adapter.require_api_key()
        model = adapter.default_model
        client_cls = AsyncGroq if provider_name == "groq" else AsyncOpenAI

        async with client_cls(
            api_key=api_key,
            timeout=settings.request_timeout_seconds,
        ) as client:
            caller = AgentToolService._create_single_turn_caller(
                client=client,
                provider=provider_name,
                model=model,
                max_retries=default_agent_config.max_llm_retries,
                retry_delay_seconds=default_agent_config.llm_retry_delay_seconds,
            )
            return await caller(messages, tools)

    return studio_llm_caller


def build_studio_graph(llm_caller=None):
    """Build the LangGraph Studio-compatible StateGraph reusing production workflow wiring."""
    cfg = default_agent_config
    caller = llm_caller or _make_studio_llm_caller(cfg.default_provider)

    workflow = StateGraph(AgentState, input_schema=StudioInput)
    workflow.add_node("prepare_state", prepare_studio_state)
    wire_agent_workflow(
        workflow,
        caller,
        config=cfg,
        entry_node="prepare_state",
    )
    workflow.add_edge("prepare_state", "llm_node")

    # Do not pass a custom checkpointer here; langgraph dev provides persistence automatically.
    return workflow.compile()


graph = build_studio_graph()
