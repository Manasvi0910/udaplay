from .messages import AgentResponse


def print_report(response: AgentResponse) -> None:
    print("=" * 78)
    print(f"Q: {response.query}")
    print("-" * 78)
    print("Agent trace:")
    for i, step in enumerate(response.trace, start=1):
        print(f"  {i}. [{step.state}] {step.detail}")
    print("-" * 78)
    print(f"Confidence: {response.confidence}  |  Source: {response.source}")
    print()
    print("Answer:")
    print(response.answer)
    if response.citations:
        print()
        print("Citations:")
        for citation in response.citations:
            print(f"  - {citation}")
    print("=" * 78)
    print()
