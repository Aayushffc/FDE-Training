import asyncio
import logging
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import HTTPException
from groq import APIError as GroqAPIError, AsyncGroq
from langsmith import traceable
from openai import APIError as OpenAIAPIError, AsyncOpenAI

from app.core.config import settings
from app.core.exceptions import LLMProviderError
from app.core.logging import log_llm_call
from app.infrastructure.llm_providers.registry import LLMProviderRegistry, default_registry
from app.modules.agents.adapters.retrieval_adapter import RetrievalAdapter
from app.modules.agents.config import AgentConfig, default_agent_config
from app.modules.agents.graph import (
    default_checkpointer,
    get_agent_task_snapshot,
    resume_agent_graph,
    run_agent_graph,
)
from app.modules.agents.nodes import LLMCaller, normalize_openai_chat_completion
from app.modules.agents.schemas import (
    AgentApprovalRequest,
    AgentChatRequest,
    AgentChatResponse,
    ToolCallRecord,
    ToolExecutionRecord,
)
from app.modules.agents.state import AgentState
from app.modules.prompts.service import PromptService, default_prompt_service

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_STATUSES = {429, 502, 504}


class AgentToolService:
    """Orchestrates LangGraph tool-calling and approval workflows across LLM providers."""

    def __init__(
        self,
        registry: LLMProviderRegistry | None = None,
        prompt_service: PromptService | None = None,
        config: AgentConfig | None = None,
        retrieval_adapter: RetrievalAdapter | None = None,
        checkpointer: Any = None,
    ) -> None:
        self.registry = registry or default_registry
        self.prompt_service = prompt_service or default_prompt_service
        self.config = config or default_agent_config
        self.retrieval_adapter = retrieval_adapter
        self.checkpointer = checkpointer or default_checkpointer
        self._thread_providers: dict[str, str] = {}

    def get_agent_system_prompt(self) -> str:
        """Dynamically load the agent order support prompt template from the database."""
        return self.prompt_service.get_system_prompt("agent_order_support")

    @staticmethod
    def _create_single_turn_caller(
        client: Any,
        provider: str,
        model: str,
        *,
        max_retries: int = 1,
        retry_delay_seconds: float = 0.25,
    ) -> LLMCaller:
        """
        Extract a single LLM turn call with bounded retry on transient upstream failures
        (rate limits 429, 502, 504/timeout). Does not retry invalid requests or auth errors.
        """

        @traceable(
            run_type="llm",
            name=f"{provider}_chat_completion",
            metadata={"ls_provider": provider, "ls_model_name": model},
        )
        async def call_llm(
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
        ) -> dict[str, Any]:
            attempts = max(0, max_retries) + 1
            last_error: LLMProviderError | None = None

            for attempt in range(attempts):
                try:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=tools,
                        tool_choice="auto",
                    )
                except (GroqAPIError, OpenAIAPIError, TimeoutError) as exc:
                    mapped = LLMProviderError.from_upstream(provider, exc)
                    last_error = mapped
                    if (
                        mapped.status_code in _TRANSIENT_HTTP_STATUSES
                        and attempt < attempts - 1
                    ):
                        logger.warning(
                            "Transient %s error (status=%s); retrying attempt %d/%d",
                            provider,
                            mapped.status_code,
                            attempt + 2,
                            attempts,
                        )
                        if retry_delay_seconds > 0:
                            await asyncio.sleep(retry_delay_seconds)
                        continue
                    raise mapped from exc

                try:
                    return normalize_openai_chat_completion(response, fallback_model=model)
                except ValueError as exc:
                    raise LLMProviderError(
                        provider,
                        f"{provider.capitalize()} returned a malformed response: {exc}",
                        status_code=502,
                    ) from exc

            assert last_error is not None
            raise last_error

        return call_llm

    def _resolve_provider_client_params(self, provider: str) -> tuple[str, str, type[Any]]:
        provider_adapter = self.registry.get(provider)
        if provider_adapter is None:
            raise LLMProviderError(
                provider,
                f"Unsupported LLM provider: {provider}",
                status_code=400,
            )

        if provider not in self.config.supported_providers:
            raise LLMProviderError(
                provider,
                f"Tool calling is only configured for {', '.join(self.config.supported_providers)} "
                f"(received '{provider}').",
                status_code=400,
            )

        api_key = provider_adapter.require_api_key()
        model = provider_adapter.default_model
        client_cls = AsyncGroq if provider == "groq" else AsyncOpenAI
        return api_key, model, client_cls

    def _build_chat_response(
        self,
        *,
        final_state: AgentState,
        provider: str,
        started_at: float,
    ) -> AgentChatResponse:
        latency_ms = round((perf_counter() - started_at) * 1000, 2)
        used_model = final_state.get("model") or ""
        in_tok = final_state.get("prompt_tokens", 0)
        out_tok = final_state.get("completion_tokens", 0)
        execution_status = final_state.get("execution_status", "completed")
        errors = list(final_state.get("errors") or [])

        if execution_status not in ("completed", "awaiting_approval"):
            logger.warning(
                "Agent graph finished with status=%s task_id=%s errors=%s",
                execution_status,
                final_state.get("task_id"),
                errors,
            )

        log_status = (
            "success"
            if execution_status in ("completed", "awaiting_approval")
            else execution_status
        )
        cost = log_llm_call(
            provider=provider,  # type: ignore[arg-type]
            model=used_model,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            status=log_status,
            error=errors[-1] if execution_status not in ("completed", "awaiting_approval") and errors else None,
        )

        tool_records = [
            ToolCallRecord(**record) for record in final_state.get("tool_results", [])
        ]
        execution_records = [
            ToolExecutionRecord(**record) for record in final_state.get("tool_executions", [])
        ]

        return AgentChatResponse(
            task_id=final_state.get("task_id"),
            reply=final_state.get("final_result") or "",
            provider=provider,  # type: ignore[arg-type]
            model=used_model,
            execution_status=execution_status,
            pending_approval=final_state.get("pending_approval"),
            tool_calls=tool_records,
            tool_executions=execution_records,
            errors=errors,
            total_latency_ms=latency_ms,
            estimated_cost_usd=cost,
        )

    async def execute_agent_graph(self, payload: AgentChatRequest) -> AgentState:
        """Run the full LangGraph workflow and return the final/paused AgentState."""
        api_key, model, client_cls = self._resolve_provider_client_params(payload.provider)
        system_prompt = self.get_agent_system_prompt()
        thread_id = payload.thread_id or str(uuid4())
        self._thread_providers[thread_id] = payload.provider

        async with client_cls(api_key=api_key, timeout=settings.request_timeout_seconds) as client:
            caller = self._create_single_turn_caller(
                client=client,
                provider=payload.provider,
                model=model,
                max_retries=self.config.max_llm_retries,
                retry_delay_seconds=self.config.llm_retry_delay_seconds,
            )
            return await run_agent_graph(
                llm_caller=caller,
                user_request=payload.message,
                system_prompt=system_prompt,
                provider=payload.provider,
                model=model,
                retrieval_adapter=self.retrieval_adapter,
                config=self.config,
                task_id=thread_id,
                thread_id=thread_id,
                checkpointer=self.checkpointer,
            )

    async def execute_agent_chat(self, payload: AgentChatRequest) -> AgentChatResponse:
        """Execute the LangGraph workflow and return normalized AgentChatResponse."""
        started_at = perf_counter()
        final_state = await self.execute_agent_graph(payload)
        return self._build_chat_response(
            final_state=final_state,
            provider=payload.provider,
            started_at=started_at,
        )

    async def resume_agent_chat(self, payload: AgentApprovalRequest) -> AgentChatResponse:
        """Resume a paused human-in-the-loop graph execution with backend-validated decision."""
        started_at = perf_counter()
        snapshot = await get_agent_task_snapshot(
            payload.thread_id,
            config=self.config,
            checkpointer=self.checkpointer,
        )
        if snapshot is None:
            raise HTTPException(
                status_code=404,
                detail=f"No agent execution found for thread_id '{payload.thread_id}'.",
            )

        provider = (
            self._thread_providers.get(payload.thread_id)
            or snapshot["state"].get("provider")
            or self.config.default_provider
        )
        api_key, model, client_cls = self._resolve_provider_client_params(provider)
        decision = {"approved": payload.approved, "reason": payload.reason}

        async with client_cls(api_key=api_key, timeout=settings.request_timeout_seconds) as client:
            caller = self._create_single_turn_caller(
                client=client,
                provider=provider,
                model=model,
                max_retries=self.config.max_llm_retries,
                retry_delay_seconds=self.config.llm_retry_delay_seconds,
            )
            final_state = await resume_agent_graph(
                llm_caller=caller,
                thread_id=payload.thread_id,
                decision=decision,
                retrieval_adapter=self.retrieval_adapter,
                config=self.config,
                checkpointer=self.checkpointer,
            )

        return self._build_chat_response(
            final_state=final_state,
            provider=provider,
            started_at=started_at,
        )

    async def get_task_status(self, thread_id: str) -> dict[str, Any]:
        """Retrieve checkpointed task state and audit trail for a given thread_id."""
        snapshot = await get_agent_task_snapshot(
            thread_id,
            config=self.config,
            checkpointer=self.checkpointer,
        )
        if snapshot is None:
            raise HTTPException(
                status_code=404,
                detail=f"No agent execution found for thread_id '{thread_id}'.",
            )

        state = snapshot["state"]
        return {
            "thread_id": thread_id,
            "next_nodes": snapshot["next_nodes"],
            "execution_status": state.get("execution_status"),
            "pending_approval": state.get("pending_approval"),
            "tool_executions": state.get("tool_executions", []),
            "tool_results": state.get("tool_results", []),
            "errors": state.get("errors", []),
            "final_result": state.get("final_result"),
            "trace": state.get("trace", []),
        }


default_agent_tool_service = AgentToolService()


def get_agent_tool_service() -> AgentToolService:
    return default_agent_tool_service
