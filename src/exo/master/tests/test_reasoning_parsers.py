"""Tests for reasoning content parsers."""

import pytest

from exo.master.reasoning_parsers import (
    ThinkTagParser,
    get_reasoning_parser,
)


class TestThinkTagParser:
    """Tests for the ThinkTagParser."""

    def test_extract_simple_thinking_block(self):
        parser = ThinkTagParser()
        text = "<think>I need to analyze this</think>Here is my response"
        result = parser.extract_reasoning(text)

        assert result.content == "Here is my response"
        assert result.reasoning == "I need to analyze this"

    def test_extract_multiple_thinking_blocks(self):
        parser = ThinkTagParser()
        text = "<think>First thought</think>Content<think>Second thought</think>More content"
        result = parser.extract_reasoning(text)

        assert result.content == "ContentMore content"
        assert result.reasoning == "First thoughtSecond thought"

    def test_no_thinking_blocks(self):
        parser = ThinkTagParser()
        text = "Just regular content"
        result = parser.extract_reasoning(text)

        assert result.content == "Just regular content"
        assert result.reasoning == ""

    def test_unclosed_thinking_block_preserved(self):
        parser = ThinkTagParser()
        text = "Start<think>Unclosed thinking"
        result = parser.extract_reasoning(text)

        # Unclosed block should be preserved in content for next chunk
        assert "<think>" in result.content
        assert result.reasoning == ""

    def test_is_in_reasoning_true(self):
        parser = ThinkTagParser()
        assert parser.is_in_reasoning("<think>Still thinking")
        assert parser.is_in_reasoning("Content<think>More thinking")

    def test_is_in_reasoning_false(self):
        parser = ThinkTagParser()
        assert not parser.is_in_reasoning("<think>Done</think>")
        assert not parser.is_in_reasoning("No thinking tags")

    def test_multiline_thinking(self):
        parser = ThinkTagParser()
        text = """<think>
Line 1
Line 2
</think>Response"""
        result = parser.extract_reasoning(text)

        assert result.content == "Response"
        assert "Line 1" in result.reasoning
        assert "Line 2" in result.reasoning

    def test_implicit_reasoning_mode(self):
        """Test when chat template adds <think> prefix, so output has no opening tag."""
        parser = ThinkTagParser()
        # Model output starts inside a think block (no opening <think>)
        text = "This is my reasoning process</think>Here is my answer"
        result = parser.extract_reasoning(text, assume_initial_reasoning=True)

        assert result.content == "Here is my answer"
        assert result.reasoning == "This is my reasoning process"

    def test_implicit_reasoning_without_end_tag(self):
        """Test implicit mode when we haven't seen </think> yet."""
        parser = ThinkTagParser()
        # Still buffering, no </think> seen
        text = "This is my reasoning process so far"
        result = parser.extract_reasoning(text, assume_initial_reasoning=True)

        # No extraction possible yet - text stays as content
        assert result.content == "This is my reasoning process so far"
        assert result.reasoning == ""

    def test_implicit_reasoning_with_subsequent_blocks(self):
        """Test implicit mode followed by normal think blocks."""
        parser = ThinkTagParser()
        text = "Initial thinking</think>Content<think>More thinking</think>Final"
        result = parser.extract_reasoning(text, assume_initial_reasoning=True)

        assert result.content == "ContentFinal"
        assert result.reasoning == "Initial thinkingMore thinking"

    def test_normal_mode_with_implicit_flag(self):
        """Test that normal <think> blocks still work when assume_initial_reasoning=True."""
        parser = ThinkTagParser()
        text = "<think>Normal thinking</think>Response"
        result = parser.extract_reasoning(text, assume_initial_reasoning=True)

        assert result.content == "Response"
        assert result.reasoning == "Normal thinking"


class TestGetReasoningParser:
    """Tests for parser registry."""

    def test_get_minimax_parser(self):
        parser = get_reasoning_parser("minimax")
        assert parser is not None
        assert isinstance(parser, ThinkTagParser)

    def test_get_think_tags_parser(self):
        parser = get_reasoning_parser("think_tags")
        assert parser is not None
        assert isinstance(parser, ThinkTagParser)

    def test_get_unknown_parser(self):
        parser = get_reasoning_parser("unknown_format")
        assert parser is None

    def test_get_none_format(self):
        parser = get_reasoning_parser(None)
        assert parser is None
