from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.modules.agents.adapters.retrieval_adapter import RetrievalAdapter
from app.modules.agents.config import AgentConfig, default_agent_config
from app.modules.agents.nodes import (
    LLMCaller,
    _build_trace_event,
    approval_node,
    limit_reached_node,
    make_llm_node,
    make_tool_node,
    route_after_approval,
    should_continue,
)
from app.modules.agents.state import AgentState, create_initial_state

default_checkpointer = MemorySaver()
_UNSET = object()


def wire_agent_workflow(
    workflow: StateGraph,
    llm_caller: LLMCaller,
    *,
    tools: list[dict[str, Any]] | None = None,
    retrieval_adapter: RetrievalAdapter | None = None,
    config: AgentConfig | None = None,
    entry_node: str = "llm_node",
) -> StateGraph:
    """
    Attach core LangGraph agent nodes and edges onto a StateGraph:
    entry -> llm_node -> should_continue -> (approval_node | tool_node | limit_reached_node | END)
    """
    cfg = config or default_agent_config
    workflow.add_node("llm_node", make_llm_node(llm_caller, tools=tools, config=cfg))
    workflow.add_node("approval_node", approval_node)
    workflow.add_node(
        "tool_node",
        make_tool_node(retrieval_adapter=retrieval_adapter, config=cfg),
    )
    workflow.add_node("limit_reached_node", limit_reached_node)

    workflow.add_edge(START, entry_node)
    workflow.add_conditional_edges(
        "llm_node",
        should_continue,
        {
            "approval_node": "approval_node",
            "tool_node": "tool_node",
            "limit_reached": "limit_reached_node",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "approval_node",
        route_after_approval,
        {
            "tool_node": "tool_node",
            "llm_node": "llm_node",
        },
    )
    workflow.add_edge("tool_node", "llm_node")
    workflow.add_edge("limit_reached_node", END)
    return workflow


def build_agent_graph(
    llm_caller: LLMCaller,
    *,
    tools: list[dict[str, Any]] | None = None,
    retrieval_adapter: RetrievalAdapter | None = None,
    config: AgentConfig | None = None,
    checkpointer: Any = _UNSET,
):
    """Build and compile the LangGraph tool-calling + approval workflow."""
    cfg = config or default_agent_config
    workflow = wire_agent_workflow(
        StateGraph(AgentState),
        llm_caller,
        tools=tools,
        retrieval_adapter=retrieval_adapter,
        config=cfg,
    )
    resolved_checkpointer = default_checkpointer if checkpointer is _UNSET else checkpointer
    return workflow.compile(checkpointer=resolved_checkpointer)


def _normalize_graph_outcome(
    raw_result: dict[str, Any],
    *,
    thread_id: str,
) -> AgentState:
    """Inspect compiled.ainvoke() output for LangGraph interrupts and set final status."""
    state = dict(raw_result)
    interrupts = state.pop("__interrupt__", None)
    if interrupts:
        first_interrupt = interrupts[0]
        payload = getattr(first_interrupt, "value", first_interrupt)
        state["execution_status"] = "awaiting_approval"
        state["pending_approval"] = payload if isinstance(payload, dict) else {"value": payload}
        state["trace"] = [
            *state.get("trace", []),
            _build_trace_event(
                state,  # type: ignore[arg-type]
                node="approval_node",
                status="awaiting_approval",
                thread_id=thread_id,
            ),
        ]
    return state  # type: ignore[return-value]


async def _invoke_compiled_safely(
    compiled: Any,
    payload: Any,
    *,
    run_config: dict[str, Any],
    fallback_state: AgentState,
    max_graph_steps: int,
    thread_id: str,
) -> AgentState:
    try:
        raw = await compiled.ainvoke(payload, config=run_config)
        return _normalize_graph_outcome(raw, thread_id=thread_id)
    except GraphRecursionError:
        err_msg = (
            f"Execution stopped safely after exceeding max_graph_steps ({max_graph_steps})."
        )
        fallback = "I could not finish processing your request within the maximum allowed workflow steps."
        state = dict(fallback_state)
        state["execution_status"] = "failed"
        state["errors"] = [*state.get("errors", []), err_msg]
        state["final_result"] = fallback
        state["messages"] = [
            *state.get("messages", []),
            {"role": "assistant", "content": fallback},
        ]
        state["trace"] = [
            *state.get("trace", []),
            _build_trace_event(
                state,  # type: ignore[arg-type]
                node="graph",
                status="recursion_limit_exceeded",
            ),
        ]
        return state  # type: ignore[return-value]


async def run_agent_graph(
    *,
    llm_caller: LLMCaller,
    user_request: str,
    system_prompt: str,
    provider: str = "groq",
    model: str = "",
    tools: list[dict[str, Any]] | None = None,
    retrieval_adapter: RetrievalAdapter | None = None,
    config: AgentConfig | None = None,
    task_id: str | None = None,
    thread_id: str | None = None,
    checkpointer: Any = _UNSET,
) -> AgentState:
    """Initialize AgentState and invoke the compiled LangGraph workflow safely."""
    cfg = config or default_agent_config
    resolved_thread_id = task_id or thread_id or str(uuid4())
    compiled = build_agent_graph(
        llm_caller,
        tools=tools,
        retrieval_adapter=retrieval_adapter,
        config=cfg,
        checkpointer=checkpointer,
    )
    initial_state = create_initial_state(
        user_request=user_request,
        system_prompt=system_prompt,
        provider=provider,
        model=model,
        max_tool_calls=cfg.max_tool_calls,
        task_id=resolved_thread_id,
    )
    run_config = {
        "recursion_limit": cfg.max_graph_steps,
        "configurable": {"thread_id": resolved_thread_id},
        "run_name": "CustomerSupportAgent",
        "metadata": {
            "task_id": resolved_thread_id,
            "provider": provider,
        },
    }
    return await _invoke_compiled_safely(
        compiled,
        initial_state,
        run_config=run_config,
        fallback_state=initial_state,
        max_graph_steps=cfg.max_graph_steps,
        thread_id=resolved_thread_id,
    )


async def resume_agent_graph(
    *,
    llm_caller: LLMCaller,
    thread_id: str,
    decision: Any,
    tools: list[dict[str, Any]] | None = None,
    retrieval_adapter: RetrievalAdapter | None = None,
    config: AgentConfig | None = None,
    checkpointer: Any = _UNSET,
) -> AgentState:
    """Resume a checkpointed graph paused at interrupt() using Command(resume=...)."""
    cfg = config or default_agent_config
    compiled = build_agent_graph(
        llm_caller,
        tools=tools,
        retrieval_adapter=retrieval_adapter,
        config=cfg,
        checkpointer=checkpointer,
    )
    run_config = {
        "recursion_limit": cfg.max_graph_steps,
        "configurable": {"thread_id": thread_id},
        "run_name": "CustomerSupportAgentResume",
        "metadata": {"task_id": thread_id},
    }
    snapshot = await compiled.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot or not snapshot.values:
        raise ValueError(f"No checkpointed agent state found for thread_id '{thread_id}'.")

    fallback_state = dict(snapshot.values)
    return await _invoke_compiled_safely(
        compiled,
        Command(resume=decision),
        run_config=run_config,
        fallback_state=fallback_state,  # type: ignore[arg-type]
        max_graph_steps=cfg.max_graph_steps,
        thread_id=thread_id,
    )


async def get_agent_task_snapshot(
    thread_id: str,
    *,
    config: AgentConfig | None = None,
    checkpointer: Any = _UNSET,
) -> dict[str, Any] | None:
    """Inspect the latest checkpointed state for a thread_id without resuming execution."""
    async def _noop_caller(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        return {"model": "", "content": "", "tool_calls": [], "prompt_tokens": 0, "completion_tokens": 0}

    compiled = build_agent_graph(_noop_caller, config=config, checkpointer=checkpointer)
    snapshot = await compiled.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot or not snapshot.values:
        return None

    values = dict(snapshot.values)
    pending_interrupts = [
        getattr(intr, "value", intr)
        for task in (snapshot.tasks or ())
        for intr in (getattr(task, "interrupts", ()) or ())
    ]
    if pending_interrupts:
        values["execution_status"] = "awaiting_approval"
        values["pending_approval"] = (
            pending_interrupts[0]
            if isinstance(pending_interrupts[0], dict)
            else {"value": pending_interrupts[0]}
        )

    return {
        "thread_id": thread_id,
        "next_nodes": list(snapshot.next or ()),
        "state": values,
    }


def get_agent_graph_mermaid(config: AgentConfig | None = None) -> str:
    """Return the Mermaid flowchart representation of the compiled LangGraph workflow."""
    async def _noop_caller(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        return {"model": "", "content": "", "tool_calls": [], "prompt_tokens": 0, "completion_tokens": 0}

    compiled = build_agent_graph(_noop_caller, config=config, checkpointer=None)
    return compiled.get_graph().draw_mermaid()
