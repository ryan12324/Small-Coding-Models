"""Example client for the vLLM-served model."""

from openai import OpenAI


def main():
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="not-needed",
    )

    # Example 1: Generate a React component
    print("=" * 60)
    print("Example 1: Generate a React component")
    print("=" * 60)

    response = client.chat.completions.create(
        model="outputs/merged_model",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert React and frontend developer. You write clean, "
                    "modern, production-ready code using React, TypeScript, and related "
                    "frontend technologies."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Create a responsive navbar component using React and Tailwind CSS "
                    "with a mobile hamburger menu that toggles navigation links."
                ),
            },
        ],
        temperature=0.2,
        max_tokens=2048,
    )

    print(response.choices[0].message.content)

    # Example 2: Fix a bug
    print("\n" + "=" * 60)
    print("Example 2: Fix a React bug")
    print("=" * 60)

    response = client.chat.completions.create(
        model="outputs/merged_model",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert React and frontend developer. You write clean, "
                    "modern, production-ready code using React, TypeScript, and related "
                    "frontend technologies."
                ),
            },
            {
                "role": "user",
                "content": """Fix the bug in this React component:

```tsx
function Counter() {
  const [count, setCount] = useState(0);

  useEffect(() => {
    const interval = setInterval(() => {
      setCount(count + 1);
    }, 1000);
  }, []);

  return <div>Count: {count}</div>;
}
```

The counter only increments to 1 and stops. Explain the bug and provide the fix.""",
            },
        ],
        temperature=0.2,
        max_tokens=1024,
    )

    print(response.choices[0].message.content)

    # Example 3: Create a custom hook
    print("\n" + "=" * 60)
    print("Example 3: Create a custom hook")
    print("=" * 60)

    response = client.chat.completions.create(
        model="outputs/merged_model",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert React and frontend developer. You write clean, "
                    "modern, production-ready code using React, TypeScript, and related "
                    "frontend technologies."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Create a custom React hook called useIntersectionObserver that "
                    "returns whether an element is visible in the viewport. Include "
                    "TypeScript types and usage example."
                ),
            },
        ],
        temperature=0.2,
        max_tokens=1024,
    )

    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
