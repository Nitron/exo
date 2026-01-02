"""Tests for tool call parsers and tool use utilities."""

import json

import pytest

from exo.master.api import tool_calls_to_response
from exo.master.tool_parsers import DeepSeekToolParser, MiniMaxToolParser, ToolCall, get_parser
from exo.worker.engines.mlx.utils_mlx import format_tools_for_deepseek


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


class TestMiniMaxToolParser:
    @pytest.fixture
    def parser(self) -> MiniMaxToolParser:
        return MiniMaxToolParser()

    def test_detect_tool_start_returns_true_when_start_token_present(
        self, parser: MiniMaxToolParser
    ) -> None:
        text = "Let me check that for you.<minimax:tool_call>"
        assert parser.detect_tool_start(text) is True

    def test_detect_tool_start_returns_false_when_no_start_token(
        self, parser: MiniMaxToolParser
    ) -> None:
        text = "Just a normal response without tools."
        assert parser.detect_tool_start(text) is False

    def test_detect_tool_end_returns_true_when_end_token_present(
        self, parser: MiniMaxToolParser
    ) -> None:
        text = '<minimax:tool_call><invoke name="test"></invoke></minimax:tool_call>'
        assert parser.detect_tool_end(text) is True

    def test_detect_tool_end_returns_false_when_no_end_token(
        self, parser: MiniMaxToolParser
    ) -> None:
        text = '<minimax:tool_call><invoke name="test">'
        assert parser.detect_tool_end(text) is False

    def test_extract_single_tool_call(self, parser: MiniMaxToolParser) -> None:
        text = """<minimax:tool_call>
<invoke name="get_weather">
<parameter name="location">Paris</parameter>
</invoke>
</minimax:tool_call>"""
        calls = parser.extract_tool_calls(text)

        assert len(calls) == 1
        assert calls[0].name == "get_weather"
        parsed = json.loads(calls[0].arguments)
        assert parsed["location"] == "Paris"
        assert calls[0].id.startswith("call_")

    def test_extract_multiple_tool_calls(self, parser: MiniMaxToolParser) -> None:
        text = """<minimax:tool_call>
<invoke name="get_weather">
<parameter name="location">Paris</parameter>
</invoke>
<invoke name="get_time">
<parameter name="timezone">UTC</parameter>
</invoke>
</minimax:tool_call>"""
        calls = parser.extract_tool_calls(text)

        assert len(calls) == 2
        assert calls[0].name == "get_weather"
        assert calls[1].name == "get_time"
        assert json.loads(calls[0].arguments)["location"] == "Paris"
        assert json.loads(calls[1].arguments)["timezone"] == "UTC"
        assert calls[0].id != calls[1].id

    def test_extract_with_multiple_parameters(self, parser: MiniMaxToolParser) -> None:
        text = """<minimax:tool_call>
<invoke name="search">
<parameter name="query">test query</parameter>
<parameter name="limit">10</parameter>
<parameter name="include_deleted">false</parameter>
</invoke>
</minimax:tool_call>"""
        calls = parser.extract_tool_calls(text)

        assert len(calls) == 1
        assert calls[0].name == "search"
        parsed = json.loads(calls[0].arguments)
        assert parsed["query"] == "test query"
        assert parsed["limit"] == 10  # Should be parsed as int
        assert parsed["include_deleted"] is False  # Should be parsed as bool

    def test_extract_returns_empty_list_when_no_tool_calls(
        self, parser: MiniMaxToolParser
    ) -> None:
        text = "Just a normal response."
        calls = parser.extract_tool_calls(text)
        assert calls == []

    def test_split_content_and_tools_with_content_before(
        self, parser: MiniMaxToolParser
    ) -> None:
        text = """Let me check the weather.<minimax:tool_call>
<invoke name="get_weather">
<parameter name="location">Paris</parameter>
</invoke>
</minimax:tool_call>"""
        content, tools = parser.split_content_and_tools(text)

        assert content == "Let me check the weather."
        assert "<minimax:tool_call>" in tools

    def test_split_content_and_tools_no_content_before(
        self, parser: MiniMaxToolParser
    ) -> None:
        text = """<minimax:tool_call>
<invoke name="get_weather">
<parameter name="location">Paris</parameter>
</invoke>
</minimax:tool_call>"""
        content, tools = parser.split_content_and_tools(text)

        assert content == ""
        assert "<minimax:tool_call>" in tools


class TestParserRegistry:
    def test_get_parser_returns_deepseek_parser(self) -> None:
        parser = get_parser("deepseek")
        assert isinstance(parser, DeepSeekToolParser)

    def test_get_parser_returns_minimax_parser(self) -> None:
        parser = get_parser("minimax")
        assert isinstance(parser, MiniMaxToolParser)

    def test_get_parser_returns_none_for_unknown_format(self) -> None:
        parser = get_parser("unknown_format")
        assert parser is None

    def test_get_parser_returns_none_for_none_input(self) -> None:
        parser = get_parser(None)
        assert parser is None


class TestFormatToolsForDeepseek:
    def test_returns_empty_string_for_empty_list(self) -> None:
        result = format_tools_for_deepseek([])
        assert result == ""

    def test_formats_single_function_tool(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                },
            }
        ]
        result = format_tools_for_deepseek(tools)

        assert "## Tools" in result
        assert "`get_weather`" in result
        assert "Get the weather for a location" in result
        assert "## Tool Call Format" in result
        assert "<｜tool▁calls▁begin｜>" in result

    def test_formats_multiple_tools(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "tool_a", "description": "A"}},
            {"type": "function", "function": {"name": "tool_b", "description": "B"}},
        ]
        result = format_tools_for_deepseek(tools)

        assert "`tool_a`" in result
        assert "`tool_b`" in result

    def test_skips_non_function_tools(self) -> None:
        tools = [
            {"type": "other", "something": "else"},
            {"type": "function", "function": {"name": "valid_tool"}},
        ]
        result = format_tools_for_deepseek(tools)

        assert "`valid_tool`" in result
        assert "other" not in result

    def test_includes_format_instructions(self) -> None:
        tools = [{"type": "function", "function": {"name": "test"}}]
        result = format_tools_for_deepseek(tools)

        assert "you MUST use this exact format" in result
        assert "<｜tool▁call▁begin｜>" in result
        assert "<｜tool▁sep｜>" in result
        assert "<｜tool▁call▁end｜>" in result


class TestToolCallsToResponse:
    def test_converts_single_tool_call(self) -> None:
        calls = [ToolCall(id="call_abc123", name="get_weather", arguments='{"loc": "NYC"}')]
        result = tool_calls_to_response(calls)

        assert len(result) == 1
        assert result[0].index == 0
        assert result[0].id == "call_abc123"
        assert result[0].type == "function"
        assert result[0].function.name == "get_weather"
        assert result[0].function.arguments == '{"loc": "NYC"}'

    def test_converts_multiple_tool_calls_with_indices(self) -> None:
        calls = [
            ToolCall(id="call_1", name="first", arguments="{}"),
            ToolCall(id="call_2", name="second", arguments="{}"),
            ToolCall(id="call_3", name="third", arguments="{}"),
        ]
        result = tool_calls_to_response(calls)

        assert len(result) == 3
        assert result[0].index == 0
        assert result[1].index == 1
        assert result[2].index == 2
        assert result[0].function.name == "first"
        assert result[1].function.name == "second"
        assert result[2].function.name == "third"

    def test_returns_empty_list_for_empty_input(self) -> None:
        result = tool_calls_to_response([])
        assert result == []

    def test_preserves_complex_json_arguments(self) -> None:
        args = json.dumps({"nested": {"key": "value"}, "array": [1, 2, 3]})
        calls = [ToolCall(id="call_x", name="complex", arguments=args)]
        result = tool_calls_to_response(calls)

        assert result[0].function.arguments == args
        parsed = json.loads(result[0].function.arguments)
        assert parsed["nested"]["key"] == "value"
