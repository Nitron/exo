"""Tool call parsers for different model families."""

import re
import uuid
from dataclasses import dataclass
from typing import Protocol


@dataclass
class ToolCall:
    """Represents a parsed tool call."""

    id: str
    name: str
    arguments: str


def generate_tool_call_id() -> str:
    """Generate a unique tool call ID in OpenAI format."""
    return f"call_{uuid.uuid4().hex[:8]}"


class ToolParser(Protocol):
    """Protocol for model-specific tool call parsers."""

    def detect_tool_start(self, text: str) -> bool:
        """Check if text contains the start of a tool call block."""
        ...

    def detect_tool_end(self, text: str) -> bool:
        """Check if text contains the end of a tool call block."""
        ...

    def extract_tool_calls(self, text: str) -> list[ToolCall]:
        """Extract tool calls from text. Returns empty list if none found."""
        ...

    def split_content_and_tools(self, text: str) -> tuple[str, str]:
        """Split text into content before tools and tool call section."""
        ...
