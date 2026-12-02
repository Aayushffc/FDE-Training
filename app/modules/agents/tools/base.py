from dataclasses import dataclass
import json
import re
from typing import Any, TypeVar
from pydantic import BaseModel

from app.core.exceptions import StructuredOutputValidationError

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(password|passwd|secret|token|api_key|apikey|ssn|card_number|cvv|authorization)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ToolMetadata:
    """Declarative metadata governing tool safety and human-approval policy."""

    name: str
    requires_approval: bool = False
    sensitive_reason: str | None = None


def redact_sensitive_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of tool arguments with sensitive keys redacted for audit logs."""
    redacted: dict[str, Any] = {}
    for key, value in arguments.items():
        if _SENSITIVE_KEY_PATTERN.search(str(key)):
            redacted[key] = "[REDACTED]"
        elif isinstance(value, dict):
            redacted[key] = redact_sensitive_arguments(value)
        else:
            redacted[key] = value
    return redacted


def parse_raw_arguments(
    tool_name: str,
    raw_arguments: dict[str, Any] | str,
) -> dict[str, Any]:
    """Parse raw tool JSON arguments once into a dictionary."""
    try:
        parsed = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    except Exception as exc:
        raise StructuredOutputValidationError(
            provider="agent_tools",
            message=f"Tool argument JSON parsing failed for '{tool_name}': {exc}",
        ) from exc

    if not isinstance(parsed, dict):
        raise StructuredOutputValidationError(
            provider="agent_tools",
            message=f"Tool arguments for '{tool_name}' must be a JSON object.",
        )
    return parsed


def validate_tool_args(
    tool_name: str,
    parsed_args: dict[str, Any],
    schema_cls: type[SchemaT],
) -> SchemaT:
    """Validate pre-parsed tool arguments against a Pydantic schema."""
    try:
        return schema_cls.model_validate(parsed_args)
    except Exception as exc:
        raise StructuredOutputValidationError(
            provider="agent_tools",
            message=f"Tool argument validation failed for '{tool_name}': {exc}",
        ) from exc
