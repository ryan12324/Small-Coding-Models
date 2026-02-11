"""Tests for the data pipeline modules."""

import json
import tempfile
from pathlib import Path

from src.data.filter_frontend import (
    count_frontend_signals,
    count_react_signals,
    passes_frontend_filter,
)
from src.data.format_sft import (
    format_commitpack,
    format_instruction_output,
    format_problem_solution,
    make_messages,
)
from src.data.quality_filter import (
    estimate_tokens,
    passes_length_filter,
    passes_refusal_filter,
)


class TestFilterFrontend:
    def test_react_import_detected(self):
        code = "import React, { useState } from 'react';"
        assert count_react_signals(code) >= 1

    def test_hooks_detected(self):
        code = "const [count, setCount] = useState(0);\nuseEffect(() => {}, []);"
        assert count_react_signals(code) >= 2

    def test_jsx_detected(self):
        code = "<MyComponent prop='value' />"
        assert count_react_signals(code) >= 1

    def test_nextjs_detected(self):
        code = "import { useRouter } from 'next/router'"
        assert count_react_signals(code) >= 1

    def test_no_frontend_in_python(self):
        code = "def hello():\n    print('hello world')"
        assert count_react_signals(code) == 0
        assert count_frontend_signals(code) == 0

    def test_frontend_signals(self):
        code = "document.getElementById('app');\nconst html = '<div class=\"responsive\">';"
        assert count_frontend_signals(code) >= 2

    def test_passes_filter_react(self):
        code = "import { useState } from 'react';\nconst [state, setState] = useState();"
        assert passes_frontend_filter(code)

    def test_passes_filter_general_frontend(self):
        code = "Add responsive CSS styles to the HTML page with proper DOM manipulation"
        assert passes_frontend_filter(code)

    def test_fails_filter_unrelated(self):
        code = "Implement a binary search tree in Python with insert and delete methods."
        assert not passes_frontend_filter(code)


class TestFormatSFT:
    def test_make_messages(self):
        messages = make_messages("Write code", "Here is the code", "You are helpful")
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"

    def test_format_problem_solution(self):
        example = {"problem": "Create a component", "solution": "function App() {}"}
        result = format_problem_solution(example, "system")
        assert result is not None
        assert len(result) == 3

    def test_format_instruction_output(self):
        example = {"instruction": "Build a button", "output": "<button>Click</button>"}
        result = format_instruction_output(example, "system")
        assert result is not None
        assert result[1]["content"] == "Build a button"

    def test_format_commitpack(self):
        example = {
            "old_contents": "const x = 1;",
            "new_contents": "const x = 2;",
            "subject": "Fix variable value",
        }
        result = format_commitpack(example, "system")
        assert result is not None
        assert "Fix variable value" in result[1]["content"]

    def test_format_missing_fields_returns_none(self):
        result = format_problem_solution({}, "system")
        assert result is None


class TestQualityFilter:
    def test_estimate_tokens(self):
        text = "hello world foo bar"
        tokens = estimate_tokens(text)
        assert tokens > 0

    def test_passes_length_filter(self):
        messages = make_messages(
            "Write a React component that handles form submission with validation",
            "function FormComponent() {\n  const [value, setValue] = useState('');\n"
            "  return <form onSubmit={handleSubmit}><input value={value} "
            "onChange={e => setValue(e.target.value)} /><button>Submit</button></form>;\n}",
        )
        assert passes_length_filter(messages)

    def test_fails_length_filter_short(self):
        messages = make_messages("hi", "ok")
        assert not passes_length_filter(messages)

    def test_passes_refusal_filter(self):
        messages = make_messages("Write code", "function hello() { return 'hi'; }")
        assert passes_refusal_filter(messages)

    def test_fails_refusal_filter(self):
        messages = make_messages("Write code", "I'm sorry, I cannot help with that request.")
        assert not passes_refusal_filter(messages)


class TestIntegration:
    def test_filter_format_pipeline(self):
        """Test that a React example passes filter and formats correctly."""
        example = {
            "instruction": "Create a React counter component using useState",
            "output": (
                "import React, { useState } from 'react';\n\n"
                "function Counter() {\n"
                "  const [count, setCount] = useState(0);\n"
                "  return (\n"
                "    <div>\n"
                "      <p>Count: {count}</p>\n"
                "      <button onClick={() => setCount(count + 1)}>+</button>\n"
                "    </div>\n"
                "  );\n"
                "}\n\n"
                "export default Counter;"
            ),
        }

        # Should pass frontend filter
        text = f"{example['instruction']}\n{example['output']}"
        assert passes_frontend_filter(text)

        # Should format correctly
        messages = format_instruction_output(example, "You are a React expert")
        assert messages is not None
        assert len(messages) == 3

        # Should pass quality filters
        assert passes_length_filter(messages)
        assert passes_refusal_filter(messages)
