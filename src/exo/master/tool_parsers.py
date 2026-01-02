"""Tool call parsers for different model families."""

import json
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


class DeepSeekToolParser:
    """Parser for DeepSeek V3.x tool call format."""

    START = "<｜tool▁calls▁begin｜>"
    END = "<｜tool▁calls▁end｜>"
    CALL_START = "<｜tool▁call▁begin｜>"
    CALL_END = "<｜tool▁call▁end｜>"
    SEP = "<｜tool▁sep｜>"

    def detect_tool_start(self, text: str) -> bool:
        """Check if text contains the start of a tool call block."""
        return self.START in text

    def detect_tool_end(self, text: str) -> bool:
        """Check if text contains the end of a tool call block."""
        return self.END in text

    def extract_tool_calls(self, text: str) -> list[ToolCall]:
        """Extract tool calls from text."""
        if self.START not in text or self.END not in text:
            return []

        # Extract the tool calls block
        start_idx = text.index(self.START) + len(self.START)
        end_idx = text.index(self.END)
        tools_block = text[start_idx:end_idx]

        # Parse individual tool calls
        calls: list[ToolCall] = []
        pattern = re.compile(
            re.escape(self.CALL_START)
            + r"(.+?)"
            + re.escape(self.SEP)
            + r"(.+?)"
            + re.escape(self.CALL_END),
            re.DOTALL,
        )

        for match in pattern.finditer(tools_block):
            name = match.group(1).strip()
            arguments = match.group(2).strip()
            calls.append(
                ToolCall(
                    id=generate_tool_call_id(),
                    name=name,
                    arguments=arguments,
                )
            )

        return calls

    def split_content_and_tools(self, text: str) -> tuple[str, str]:
        """Split text into content before tools and tool call section."""
        if self.START not in text:
            return text, ""

        start_idx = text.index(self.START)
        return text[:start_idx], text[start_idx:]


class MiniMaxToolParser:
    """Parser for MiniMax M2.x tool call format.

    MiniMax uses XML-style tool calls:
    <minimax:tool_call>
    <invoke name="tool-name">
    <parameter name="param-key">param-value</parameter>
    </invoke>
    </minimax:tool_call>
    """

    START = "<minimax:tool_call>"
    END = "</minimax:tool_call>"

    def detect_tool_start(self, text: str) -> bool:
        """Check if text contains the start of a tool call block."""
        return self.START in text

    def detect_tool_end(self, text: str) -> bool:
        """Check if text contains the end of a tool call block."""
        return self.END in text

    def extract_tool_calls(self, text: str) -> list[ToolCall]:
        """Extract tool calls from text."""
        if self.START not in text or self.END not in text:
            return []

        # Extract the tool calls block
        start_idx = text.index(self.START) + len(self.START)
        end_idx = text.index(self.END)
        tools_block = text[start_idx:end_idx]

        # Parse individual invoke elements
        calls: list[ToolCall] = []
        invoke_pattern = re.compile(
            r'<invoke\s+name="([^"]+)">(.*?)</invoke>',
            re.DOTALL,
        )

        for match in invoke_pattern.finditer(tools_block):
            name = match.group(1).strip()
            invoke_body = match.group(2)

            # Extract parameters
            param_pattern = re.compile(
                r'<parameter\s+name="([^"]+)">([^<]*)</parameter>',
                re.DOTALL,
            )
            params: dict[str, str | int | float | bool | None] = {}
            for param_match in param_pattern.finditer(invoke_body):
                param_name = param_match.group(1)
                param_value = param_match.group(2).strip()
                # Try to parse as JSON value (handles numbers, booleans, null)
                try:
                    params[param_name] = json.loads(param_value)
                except json.JSONDecodeError:
                    # Keep as string if not valid JSON
                    params[param_name] = param_value

            calls.append(
                ToolCall(
                    id=generate_tool_call_id(),
                    name=name,
                    arguments=json.dumps(params),
                )
            )

        return calls

    def split_content_and_tools(self, text: str) -> tuple[str, str]:
        """Split text into content before tools and tool call section."""
        if self.START not in text:
            return text, ""

        start_idx = text.index(self.START)
        return text[:start_idx], text[start_idx:]


# Parser registry - maps tool_format strings to parser instances
TOOL_PARSERS: dict[str, ToolParser] = {
    "deepseek": DeepSeekToolParser(),
    "minimax": MiniMaxToolParser(),
}


def get_parser(tool_format: str | None) -> ToolParser | None:
    """Get the appropriate parser for a tool format.

    Args:
        tool_format: The tool format string from model metadata, or None.

    Returns:
        A ToolParser instance if the format is supported, None otherwise.
    """
    if tool_format is None:
        return None
    return TOOL_PARSERS.get(tool_format)
