"""Reasoning content parsers for extracting thinking blocks from model outputs.

Different models use different formats for emitting thinking/reasoning content.
This module provides extensible parsers to extract and strip reasoning content.
"""

import re
from dataclasses import dataclass
from typing import Protocol


@dataclass
class ReasoningResult:
    """Result of parsing reasoning content from text."""

    content: str  # The remaining content after stripping reasoning
    reasoning: str  # The extracted reasoning content


class ReasoningParser(Protocol):
    """Protocol for model-specific reasoning content parsers."""

    def is_in_reasoning(self, text: str) -> bool:
        """Check if text is currently inside a reasoning block."""
        ...

    def extract_reasoning(self, text: str, assume_initial_reasoning: bool = False) -> ReasoningResult:
        """Extract reasoning content from text.

        Args:
            text: The text to parse
            assume_initial_reasoning: If True, treat text before the first
                closing tag as reasoning content even without an opening tag.

        Returns the text with reasoning tags stripped and the extracted reasoning.
        """
        ...


class ThinkTagParser:
    """Parser for <think>...</think> format used by MiniMax, DeepSeek, and others.

    Handles streaming where we may receive partial tags or incomplete blocks.
    """

    START_TAG = "<think>"
    END_TAG = "</think>"

    def is_in_reasoning(self, text: str) -> bool:
        """Check if text ends inside an unclosed reasoning block.

        Handles the case where the chat template already added <think> prefix,
        so we may start implicitly in reasoning mode. In that case, we're in
        reasoning if we haven't seen any </think> tags yet.
        """
        start_count = text.count(self.START_TAG)
        end_count = text.count(self.END_TAG)

        # If we have more starts than ends, we're clearly in reasoning
        if start_count > end_count:
            return True

        # If we have no tags at all, we might be in implicit reasoning mode
        # (waiting for the first </think>). Check if text doesn't look like
        # final content (no </think> seen yet).
        if start_count == 0 and end_count == 0:
            # We're potentially in implicit reasoning mode - the caller
            # needs to track state to know for sure
            return False

        return False

    def extract_reasoning(self, text: str, assume_initial_reasoning: bool = False) -> ReasoningResult:
        """Extract all <think>...</think> blocks from text.

        If there's an unclosed <think> at the end, leaves it in the content
        for the next chunk to handle.

        Args:
            text: The text to parse
            assume_initial_reasoning: If True, treat text before the first
                </think> as reasoning content even without an opening <think>.
                This handles models where the chat template adds the <think> prefix.
        """
        reasoning_parts: list[str] = []
        content_parts: list[str] = []

        # Handle the case where we start implicitly in reasoning mode
        # (chat template added <think> prefix, so model output starts inside reasoning)
        if assume_initial_reasoning and self.END_TAG in text and self.START_TAG not in text.split(self.END_TAG)[0]:
            # There's a </think> but no <think> before it - we're in implicit reasoning mode
            first_end = text.find(self.END_TAG)
            reasoning_parts.append(text[:first_end])
            text = text[first_end + len(self.END_TAG) :]

        # Pattern matches complete <think>...</think> blocks
        pattern = re.compile(
            re.escape(self.START_TAG) + r"(.*?)" + re.escape(self.END_TAG),
            re.DOTALL,
        )

        last_end = 0
        for match in pattern.finditer(text):
            # Add content before this match
            content_parts.append(text[last_end : match.start()])
            # Extract reasoning content
            reasoning_parts.append(match.group(1))
            last_end = match.end()

        # Add remaining content after last match
        remaining = text[last_end:]

        # Check if there's an unclosed <think> at the end
        if self.START_TAG in remaining:
            start_idx = remaining.rfind(self.START_TAG)
            # Add content before the unclosed tag
            content_parts.append(remaining[:start_idx])
            # Keep the unclosed tag + content for next chunk
            content_parts.append(remaining[start_idx:])
        else:
            content_parts.append(remaining)

        return ReasoningResult(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
        )


class QwenThinkParser:
    """Parser for Qwen's reasoning format.

    Qwen uses the same <think>...</think> format as MiniMax.
    """

    def __init__(self) -> None:
        self._delegate = ThinkTagParser()

    def is_in_reasoning(self, text: str) -> bool:
        return self._delegate.is_in_reasoning(text)

    def extract_reasoning(self, text: str, assume_initial_reasoning: bool = False) -> ReasoningResult:
        return self._delegate.extract_reasoning(text, assume_initial_reasoning)


class DeepSeekReasoningParser:
    """Parser for DeepSeek's reasoning format.

    DeepSeek-R1 uses <think>...</think> tags similar to MiniMax.
    """

    def __init__(self) -> None:
        self._delegate = ThinkTagParser()

    def is_in_reasoning(self, text: str) -> bool:
        return self._delegate.is_in_reasoning(text)

    def extract_reasoning(self, text: str, assume_initial_reasoning: bool = False) -> ReasoningResult:
        return self._delegate.extract_reasoning(text, assume_initial_reasoning)


# Parser registry - maps reasoning_format strings to parser instances
REASONING_PARSERS: dict[str, ReasoningParser] = {
    "think_tags": ThinkTagParser(),
    "minimax": ThinkTagParser(),
    "qwen": QwenThinkParser(),
    "deepseek": DeepSeekReasoningParser(),
}


def get_reasoning_parser(reasoning_format: str | None) -> ReasoningParser | None:
    """Get the appropriate parser for a reasoning format.

    Args:
        reasoning_format: The reasoning format string from model metadata, or None.

    Returns:
        A ReasoningParser instance if the format is supported, None otherwise.
    """
    if reasoning_format is None:
        return None
    return REASONING_PARSERS.get(reasoning_format)
