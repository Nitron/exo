"""Tests for tool call parsers."""

import json

import pytest

from exo.master.tool_parsers import DeepSeekToolParser, ToolCall, get_parser


class TestDeepSeekToolParser:
    @pytest.fixture
    def parser(self) -> DeepSeekToolParser:
        return DeepSeekToolParser()

    def test_detect_tool_start_returns_true_when_start_token_present(
        self, parser: DeepSeekToolParser
    ) -> None:
        text = "Let me check that for you.<｜tool▁calls▁begin｜>"
        assert parser.detect_tool_start(text) is True

    def test_detect_tool_start_returns_false_when_no_start_token(
        self, parser: DeepSeekToolParser
    ) -> None:
        text = "Just a normal response without tools."
        assert parser.detect_tool_start(text) is False

    def test_detect_tool_end_returns_true_when_end_token_present(
        self, parser: DeepSeekToolParser
    ) -> None:
        text = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        assert parser.detect_tool_end(text) is True

    def test_detect_tool_end_returns_false_when_no_end_token(
        self, parser: DeepSeekToolParser
    ) -> None:
        text = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather"
        assert parser.detect_tool_end(text) is False

    def test_extract_single_tool_call(self, parser: DeepSeekToolParser) -> None:
        text = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"location": "Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
        calls = parser.extract_tool_calls(text)

        assert len(calls) == 1
        assert calls[0].name == "get_weather"
        assert calls[0].arguments == '{"location": "Paris"}'
        assert calls[0].id.startswith("call_")
        assert len(calls[0].id) == 13  # "call_" + 8 hex chars

    def test_extract_multiple_tool_calls(self, parser: DeepSeekToolParser) -> None:
        text = (
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"location": "Paris"}<｜tool▁call▁end｜>'
            '<｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{"timezone": "UTC"}<｜tool▁call▁end｜>'
            "<｜tool▁calls▁end｜>"
        )
        calls = parser.extract_tool_calls(text)

        assert len(calls) == 2
        assert calls[0].name == "get_weather"
        assert calls[0].arguments == '{"location": "Paris"}'
        assert calls[1].name == "get_time"
        assert calls[1].arguments == '{"timezone": "UTC"}'
        # Each call should have unique ID
        assert calls[0].id != calls[1].id

    def test_extract_returns_empty_list_when_no_tool_calls(
        self, parser: DeepSeekToolParser
    ) -> None:
        text = "Just a normal response."
        calls = parser.extract_tool_calls(text)
        assert calls == []

    def test_split_content_and_tools_with_content_before(
        self, parser: DeepSeekToolParser
    ) -> None:
        text = 'Let me check the weather.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"location": "Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
        content, tools = parser.split_content_and_tools(text)

        assert content == "Let me check the weather."
        assert "<｜tool▁calls▁begin｜>" in tools

    def test_split_content_and_tools_no_content_before(
        self, parser: DeepSeekToolParser
    ) -> None:
        text = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"location": "Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
        content, tools = parser.split_content_and_tools(text)

        assert content == ""
        assert "<｜tool▁calls▁begin｜>" in tools

    def test_extract_with_complex_json_arguments(
        self, parser: DeepSeekToolParser
    ) -> None:
        args = json.dumps({"query": "test", "options": {"limit": 10, "offset": 0}})
        text = f"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>search<｜tool▁sep｜>{args}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        calls = parser.extract_tool_calls(text)

        assert len(calls) == 1
        assert calls[0].name == "search"
        # Verify arguments is valid JSON
        parsed = json.loads(calls[0].arguments)
        assert parsed["query"] == "test"
        assert parsed["options"]["limit"] == 10


class TestParserRegistry:
    def test_get_parser_returns_deepseek_parser(self) -> None:
        parser = get_parser("deepseek")
        assert isinstance(parser, DeepSeekToolParser)

    def test_get_parser_returns_none_for_unknown_format(self) -> None:
        parser = get_parser("unknown_format")
        assert parser is None

    def test_get_parser_returns_none_for_none_input(self) -> None:
        parser = get_parser(None)
        assert parser is None
