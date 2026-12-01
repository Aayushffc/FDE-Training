from typing import Any

from app.modules.agents.adapters.retrieval_adapter import (
    RetrievalAdapter,
    default_retrieval_adapter,
)
from app.modules.agents.config import AgentConfig, default_agent_config
from app.modules.agents.schemas import SearchKnowledgeArgs

SEARCH_KNOWLEDGE_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": (
            "Search the customer-support knowledge base and policy documents using RAG "
            "for answers grounded in stored documentation with source citations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language question to look up in the knowledge base.",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "default": default_agent_config.default_rag_top_k,
                    "description": (
                        f"Number of top chunks to evaluate (1 to 10; default: {default_agent_config.default_rag_top_k})."
                    ),
                },
                "strategy": {
                    "type": "string",
                    "enum": ["hybrid", "vector", "keyword"],
                    "default": default_agent_config.default_rag_strategy,
                    "description": f"Retrieval strategy (default: {default_agent_config.default_rag_strategy}).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def _resolve_rag_params(
    args: SearchKnowledgeArgs,
    agent_config: AgentConfig | None = None,
) -> tuple[int, str, bool]:
    cfg = agent_config or default_agent_config
    top_k = args.top_k if args.top_k is not None else cfg.default_rag_top_k
    strategy = args.strategy if args.strategy is not None else cfg.default_rag_strategy
    return top_k, strategy, cfg.default_rag_rerank


def execute_search_knowledge(
    args: SearchKnowledgeArgs,
    retrieval_adapter: RetrievalAdapter | None = None,
    agent_config: AgentConfig | None = None,
) -> dict[str, Any]:
    """Delegate knowledge search synchronously to the existing RAGService via RetrievalAdapter."""
    adapter = retrieval_adapter or default_retrieval_adapter
    top_k, strategy, rerank = _resolve_rag_params(args, agent_config=agent_config)
    return adapter.search_knowledge(
        query=args.query,
        top_k=top_k,
        strategy=strategy,
        rerank=rerank,
    )


async def execute_search_knowledge_async(
    args: SearchKnowledgeArgs,
    retrieval_adapter: RetrievalAdapter | None = None,
    agent_config: AgentConfig | None = None,
) -> dict[str, Any]:
    """Delegate knowledge search asynchronously without blocking the event loop."""
    adapter = retrieval_adapter or default_retrieval_adapter
    top_k, strategy, rerank = _resolve_rag_params(args, agent_config=agent_config)
    return await adapter.asearch_knowledge(
        query=args.query,
        top_k=top_k,
        strategy=strategy,
        rerank=rerank,
    )
