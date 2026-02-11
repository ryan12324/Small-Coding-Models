"""Custom React component generation evaluation."""

import json
from pathlib import Path

from src.evaluation.metrics import compute_pass_at_k

# Custom React benchmark: 50 tasks across 5 categories
# Each task has an instruction and basic validation criteria
REACT_BENCHMARK = [
    # ---- Category: Basic Components (10) ----
    {
        "id": "basic_01",
        "category": "basic_components",
        "instruction": "Create a React Button component that accepts label, onClick, disabled, and variant (primary/secondary) props. Use TypeScript.",
        "required_patterns": ["interface|type.*Props", "onClick", "disabled", "variant", "button"],
    },
    {
        "id": "basic_02",
        "category": "basic_components",
        "instruction": "Create a React Card component with header, body, and footer sections. It should accept children and a title prop.",
        "required_patterns": ["title", "children", "header|Header", "footer|Footer"],
    },
    {
        "id": "basic_03",
        "category": "basic_components",
        "instruction": "Create a Modal component in React that renders an overlay, supports open/close state, and closes when clicking the backdrop.",
        "required_patterns": ["modal|Modal", "open|isOpen|visible", "onClose|close", "overlay|backdrop"],
    },
    {
        "id": "basic_04",
        "category": "basic_components",
        "instruction": "Create a Dropdown select component in React with options passed as props and an onChange handler.",
        "required_patterns": ["option|Option", "onChange|onSelect", "select|dropdown"],
    },
    {
        "id": "basic_05",
        "category": "basic_components",
        "instruction": "Create a responsive Navbar component with a logo, navigation links, and a mobile hamburger menu toggle.",
        "required_patterns": ["nav|Navbar", "logo|Logo", "link|Link|menu", "mobile|hamburger|toggle"],
    },
    {
        "id": "basic_06",
        "category": "basic_components",
        "instruction": "Create a Form component with name and email fields, validation, and a submit handler.",
        "required_patterns": ["form|Form", "name", "email", "submit|onSubmit", "valid"],
    },
    {
        "id": "basic_07",
        "category": "basic_components",
        "instruction": "Create a data Table component that accepts columns and rows as props and renders a sortable HTML table.",
        "required_patterns": ["table|Table", "column|columns", "row|rows", "sort"],
    },
    {
        "id": "basic_08",
        "category": "basic_components",
        "instruction": "Create an Accordion component where clicking a section header expands/collapses its content.",
        "required_patterns": ["accordion|Accordion", "expand|collapse|open|active", "click|onClick|toggle"],
    },
    {
        "id": "basic_09",
        "category": "basic_components",
        "instruction": "Create a Tabs component that renders tab headers and shows the content of the active tab.",
        "required_patterns": ["tab|Tab", "active|selected|current", "content|panel"],
    },
    {
        "id": "basic_10",
        "category": "basic_components",
        "instruction": "Create a Tooltip component that shows a text popup on hover over its children.",
        "required_patterns": ["tooltip|Tooltip", "hover|mouse|onMouse", "children", "text|content|message"],
    },
    # ---- Category: Hooks Usage (10) ----
    {
        "id": "hooks_01",
        "category": "hooks",
        "instruction": "Create a custom useLocalStorage hook that syncs state with localStorage. It should accept a key and initial value.",
        "required_patterns": ["useLocalStorage", "localStorage", "useState", "key"],
    },
    {
        "id": "hooks_02",
        "category": "hooks",
        "instruction": "Create a custom useDebounce hook that debounces a value by a given delay in milliseconds.",
        "required_patterns": ["useDebounce", "useEffect", "setTimeout|delay", "value"],
    },
    {
        "id": "hooks_03",
        "category": "hooks",
        "instruction": "Create a component that uses useEffect to fetch data from an API on mount and displays loading, error, and success states.",
        "required_patterns": ["useEffect", "fetch|axios", "loading", "error"],
    },
    {
        "id": "hooks_04",
        "category": "hooks",
        "instruction": "Create a ThemeContext using React.createContext and useContext, with a ThemeProvider that wraps the app and a useTheme hook.",
        "required_patterns": ["createContext", "useContext", "ThemeProvider|Provider", "useTheme"],
    },
    {
        "id": "hooks_05",
        "category": "hooks",
        "instruction": "Create a form component that uses useReducer for complex form state management with multiple fields and validation.",
        "required_patterns": ["useReducer", "dispatch", "action|reducer", "valid"],
    },
    {
        "id": "hooks_06",
        "category": "hooks",
        "instruction": "Create a component with an expensive computation that uses useMemo to memoize the result, only recomputing when dependencies change.",
        "required_patterns": ["useMemo", "expensive|compute|calculate"],
    },
    {
        "id": "hooks_07",
        "category": "hooks",
        "instruction": "Create a parent component that passes a memoized callback via useCallback to a child component to prevent unnecessary re-renders.",
        "required_patterns": ["useCallback", "React\\.memo|memo", "child|Child"],
    },
    {
        "id": "hooks_08",
        "category": "hooks",
        "instruction": "Create a custom useFetch hook that handles GET requests with loading state, error handling, and data caching.",
        "required_patterns": ["useFetch", "loading", "error", "data"],
    },
    {
        "id": "hooks_09",
        "category": "hooks",
        "instruction": "Create a component that uses useRef to focus an input element programmatically when a button is clicked.",
        "required_patterns": ["useRef", "focus", "ref", "button|click"],
    },
    {
        "id": "hooks_10",
        "category": "hooks",
        "instruction": "Create a custom useMediaQuery hook that returns whether a CSS media query matches, updating on window resize.",
        "required_patterns": ["useMediaQuery", "matchMedia|mediaQuery", "resize|addEventListener"],
    },
    # ---- Category: State Management (10) ----
    {
        "id": "state_01",
        "category": "state_management",
        "instruction": "Create a controlled form with React that handles input changes, validates on blur, and shows inline error messages.",
        "required_patterns": ["useState|useReducer", "onChange", "onBlur|blur", "error"],
    },
    {
        "id": "state_02",
        "category": "state_management",
        "instruction": "Create a todo list app with add, toggle complete, and delete functionality using React state.",
        "required_patterns": ["useState|useReducer", "add|Add", "delete|remove|Delete", "complete|toggle"],
    },
    {
        "id": "state_03",
        "category": "state_management",
        "instruction": "Create a search filter component that filters a list of items in real-time as the user types.",
        "required_patterns": ["filter", "search|Search", "useState", "onChange|input"],
    },
    {
        "id": "state_04",
        "category": "state_management",
        "instruction": "Create a paginated list component that displays items in pages with next/previous navigation and page numbers.",
        "required_patterns": ["page|Page|pagination", "next|prev", "useState"],
    },
    {
        "id": "state_05",
        "category": "state_management",
        "instruction": "Create a shopping cart component with add to cart, remove from cart, update quantity, and total price calculation.",
        "required_patterns": ["cart|Cart", "add|remove", "quantity", "total|price"],
    },
    {
        "id": "state_06",
        "category": "state_management",
        "instruction": "Create a multi-step form wizard with next/back navigation, progress indicator, and form data persistence across steps.",
        "required_patterns": ["step|Step", "next|back|prev", "progress", "useState|useReducer"],
    },
    {
        "id": "state_07",
        "category": "state_management",
        "instruction": "Create a notification/toast system with auto-dismiss, different types (success/error/warning), and a queue.",
        "required_patterns": ["toast|notification|Toast", "success|error|warning", "dismiss|remove|timeout"],
    },
    {
        "id": "state_08",
        "category": "state_management",
        "instruction": "Create a drag-and-drop sortable list using React state (without external libraries).",
        "required_patterns": ["drag|Drag|onDrag", "drop|onDrop", "sort|order|index"],
    },
    {
        "id": "state_09",
        "category": "state_management",
        "instruction": "Create an undo/redo system for a text editor component using React state.",
        "required_patterns": ["undo|Undo", "redo|Redo", "history|stack"],
    },
    {
        "id": "state_10",
        "category": "state_management",
        "instruction": "Create a real-time countdown timer component with start, pause, and reset controls.",
        "required_patterns": ["timer|Timer|countdown", "start|pause|reset", "setInterval|setTimeout"],
    },
    # ---- Category: Styling & Layout (10) ----
    {
        "id": "style_01",
        "category": "styling",
        "instruction": "Create a responsive grid layout component using CSS Grid that adjusts columns based on screen size. Use Tailwind CSS classes.",
        "required_patterns": ["grid|Grid", "col|column", "sm:|md:|lg:|responsive"],
    },
    {
        "id": "style_02",
        "category": "styling",
        "instruction": "Create a dark mode toggle component that switches between light and dark themes using CSS custom properties and React context.",
        "required_patterns": ["dark|theme|Theme", "toggle|switch", "context|Context|useContext"],
    },
    {
        "id": "style_03",
        "category": "styling",
        "instruction": "Create an animated page transition component using CSS transitions or Framer Motion.",
        "required_patterns": ["transition|animation|animate", "enter|exit|mount"],
    },
    {
        "id": "style_04",
        "category": "styling",
        "instruction": "Create a React component using CSS Modules for scoped styling with a card layout.",
        "required_patterns": ["module|Module|styles", "import.*\\.module", "className"],
    },
    {
        "id": "style_05",
        "category": "styling",
        "instruction": "Create a responsive image gallery with a masonry layout and lightbox preview on click.",
        "required_patterns": ["gallery|Gallery", "image|img", "masonry|grid|column", "lightbox|preview|modal"],
    },
    {
        "id": "style_06",
        "category": "styling",
        "instruction": "Create a skeleton loading component that shows animated placeholder content while data is loading.",
        "required_patterns": ["skeleton|Skeleton", "loading|placeholder", "animation|animate|pulse"],
    },
    {
        "id": "style_07",
        "category": "styling",
        "instruction": "Create a responsive sidebar navigation that collapses to icons on small screens.",
        "required_patterns": ["sidebar|Sidebar", "collapse|icon|responsive", "nav|menu"],
    },
    {
        "id": "style_08",
        "category": "styling",
        "instruction": "Create a styled progress bar component with customizable color, size, label, and animation.",
        "required_patterns": ["progress|Progress", "width|percent", "color|style"],
    },
    {
        "id": "style_09",
        "category": "styling",
        "instruction": "Create a CSS-in-JS styled component system using tagged template literals (like styled-components).",
        "required_patterns": ["styled|css", "template|tagged", "component|Component"],
    },
    {
        "id": "style_10",
        "category": "styling",
        "instruction": "Create a responsive hero section component with background image, overlay text, and a CTA button using Tailwind CSS.",
        "required_patterns": ["hero|Hero", "background|bg", "text|heading|title", "button|cta|CTA"],
    },
    # ---- Category: Integration (10) ----
    {
        "id": "integration_01",
        "category": "integration",
        "instruction": "Create a React component that fetches data from a REST API with loading and error states, using async/await.",
        "required_patterns": ["fetch|axios", "async|await", "loading", "error", "useEffect|useQuery"],
    },
    {
        "id": "integration_02",
        "category": "integration",
        "instruction": "Create an Error Boundary component that catches JavaScript errors in its child tree and displays a fallback UI.",
        "required_patterns": ["ErrorBoundary|componentDidCatch|getDerivedStateFromError", "fallback|error"],
    },
    {
        "id": "integration_03",
        "category": "integration",
        "instruction": "Create a React component that uses React.lazy and Suspense for code-splitting a heavy component.",
        "required_patterns": ["lazy|React\\.lazy", "Suspense", "import\\(", "fallback|loading"],
    },
    {
        "id": "integration_04",
        "category": "integration",
        "instruction": "Create a React Router setup with nested routes, a layout component, and a 404 not-found page.",
        "required_patterns": ["Route|Router|BrowserRouter", "Outlet|children|nested", "404|NotFound|not.found"],
    },
    {
        "id": "integration_05",
        "category": "integration",
        "instruction": "Create an authentication guard (ProtectedRoute) component that redirects unauthenticated users to a login page.",
        "required_patterns": ["auth|Auth|Protected", "redirect|Navigate", "login|Login", "Route|route"],
    },
    {
        "id": "integration_06",
        "category": "integration",
        "instruction": "Create a React component that implements infinite scroll, loading more items when the user scrolls to the bottom.",
        "required_patterns": ["scroll|Scroll|onScroll", "IntersectionObserver|scroll", "load|fetch|more"],
    },
    {
        "id": "integration_07",
        "category": "integration",
        "instruction": "Create a file upload component with drag-and-drop support, file type validation, and upload progress.",
        "required_patterns": ["upload|Upload", "drag|drop|onDrop", "file|File", "progress|percent"],
    },
    {
        "id": "integration_08",
        "category": "integration",
        "instruction": "Create a React component that connects to a WebSocket and displays real-time messages.",
        "required_patterns": ["WebSocket|websocket|socket", "message|Message", "useEffect", "connect|open"],
    },
    {
        "id": "integration_09",
        "category": "integration",
        "instruction": "Create a React Hook Form integration with Zod schema validation for a registration form.",
        "required_patterns": ["useForm|react-hook-form", "zod|schema|z\\.", "register|validation"],
    },
    {
        "id": "integration_10",
        "category": "integration",
        "instruction": "Create a server-side rendered page component for Next.js with getServerSideProps that fetches and displays user data.",
        "required_patterns": ["getServerSideProps|getStaticProps", "props|Props", "fetch|data"],
    },
]


def evaluate_completion(completion: str, task: dict) -> bool:
    """Check if a completion satisfies the task requirements.

    Uses pattern matching on required_patterns. Each pattern is a regex
    that must appear somewhere in the generated code.
    """
    import re

    if not completion or len(completion.strip()) < 20:
        return False

    patterns = task.get("required_patterns", [])
    matched = 0
    for pattern in patterns:
        if re.search(pattern, completion, re.IGNORECASE):
            matched += 1

    # Require at least 60% of patterns to match
    threshold = max(1, int(len(patterns) * 0.6))
    return matched >= threshold


def evaluate(
    model_path: str,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    results_dir: str = "outputs/eval_results",
) -> dict:
    """Run custom React component evaluation using vLLM.

    Args:
        model_path: Path to the merged model.
        temperature: Generation temperature.
        max_tokens: Max tokens to generate per task.
        results_dir: Directory to save results.

    Returns:
        Dict with pass rate by category and overall.
    """
    from vllm import LLM, SamplingParams

    print(f"Loading model from: {model_path}")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        max_model_len=4096,
        dtype="float16",
        trust_remote_code=False,
    )

    system_prompt = (
        "You are an expert React and frontend developer. You write clean, "
        "modern, production-ready code using React, TypeScript, and related "
        "frontend technologies."
    )

    # Format prompts
    prompts = []
    for task in REACT_BENCHMARK:
        prompt = (
            f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n"
            f"{task['instruction']} [/INST] "
        )
        prompts.append(prompt)

    params = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
    )

    print(f"Generating completions for {len(prompts)} React tasks...")
    outputs = llm.generate(prompts, params)

    # Score results
    category_results = {}
    all_results = []

    for task, output in zip(REACT_BENCHMARK, outputs):
        completion = output.outputs[0].text
        passed = evaluate_completion(completion, task)

        category = task["category"]
        if category not in category_results:
            category_results[category] = {"total": 0, "passed": 0}
        category_results[category]["total"] += 1
        category_results[category]["passed"] += int(passed)

        all_results.append({
            "task_id": task["id"],
            "category": category,
            "passed": passed,
            "completion_length": len(completion),
        })

    # Compute scores
    overall_passed = sum(r["passed"] for r in all_results)
    overall_total = len(all_results)

    results = {
        "benchmark": "custom_react_50",
        "overall_pass_rate": round(overall_passed / overall_total, 4),
        "overall_passed": overall_passed,
        "overall_total": overall_total,
        "by_category": {},
        "details": all_results,
    }

    for cat, counts in category_results.items():
        rate = counts["passed"] / counts["total"]
        results["by_category"][cat] = {
            "pass_rate": round(rate, 4),
            "passed": counts["passed"],
            "total": counts["total"],
        }

    # Save
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    with open(results_path / "custom_react.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print report
    print(f"\nCustom React Benchmark Results:")
    print(f"  Overall: {overall_passed}/{overall_total} ({results['overall_pass_rate']:.1%})")
    for cat, scores in results["by_category"].items():
        print(f"  {cat}: {scores['passed']}/{scores['total']} ({scores['pass_rate']:.1%})")

    return results


if __name__ == "__main__":
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Evaluate on custom React benchmark")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_path = args.model_path or config["model_path"]
    bench_cfg = config["benchmarks"].get("custom_react", {})

    evaluate(
        model_path=model_path,
        temperature=bench_cfg.get("temperature", 0.2),
        max_tokens=bench_cfg.get("max_tokens", 2048),
        results_dir=config.get("results_dir", "outputs/eval_results"),
    )
