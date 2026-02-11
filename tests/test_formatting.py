"""Tests for SFT formatting and chat template."""

from src.data.format_sft import (
    DEFAULT_SYSTEM_PROMPT,
    FORMAT_HANDLERS,
    format_chatml,
    make_messages,
)


class TestChatMLFormat:
    def test_chatml_with_system(self):
        example = {
            "messages": [
                {"role": "system", "content": "Original system prompt"},
                {"role": "user", "content": "Build a navbar"},
                {"role": "assistant", "content": "function Navbar() {}"},
            ]
        }
        result = format_chatml(example, "Custom system prompt")
        assert result is not None
        # System prompt should be overridden
        assert result[0]["content"] == "Custom system prompt"
        assert result[1]["role"] == "user"
        assert result[2]["role"] == "assistant"

    def test_chatml_without_system(self):
        example = {
            "messages": [
                {"role": "user", "content": "Build a modal"},
                {"role": "assistant", "content": "function Modal() {}"},
            ]
        }
        result = format_chatml(example, "System prompt")
        assert result is not None
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "System prompt"

    def test_chatml_invalid_returns_none(self):
        example = {"messages": [{"role": "user", "content": "Hello"}]}
        result = format_chatml(example, "System")
        # No assistant message -> None
        assert result is None


class TestFormatHandlers:
    def test_all_handlers_registered(self):
        expected = [
            "chatml", "problem_solution", "instruction_output",
            "question_answer", "instruction_input_output",
            "instruction_response", "commitpack",
        ]
        for fmt in expected:
            assert fmt in FORMAT_HANDLERS, f"Missing handler: {fmt}"

    def test_default_system_prompt_nonempty(self):
        assert len(DEFAULT_SYSTEM_PROMPT) > 0
        assert "React" in DEFAULT_SYSTEM_PROMPT


class TestMakeMessages:
    def test_with_system_prompt(self):
        msgs = make_messages("instruction", "response", "system")
        assert len(msgs) == 3

    def test_without_system_prompt(self):
        msgs = make_messages("instruction", "response", "")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"

    def test_strips_whitespace(self):
        msgs = make_messages("  hello  ", "  world  ", "system")
        assert msgs[1]["content"] == "hello"
        assert msgs[2]["content"] == "world"
