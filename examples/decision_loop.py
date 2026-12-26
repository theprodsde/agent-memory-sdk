"""Handle a miss, replay an answer, and check an answer that may be stale.

Run from the repository root: python examples/decision_loop.py
The local dictionary stands in for a tool or a human who can confirm an answer.
No model, network connection, or API key is used.
"""

from tempfile import TemporaryDirectory

from agent_memory import Memory, MemoryAction, MemoryType


def answer(memory: Memory, query: str, current_answers: dict[str, str]) -> tuple[MemoryAction, str]:
    decision = memory.resolve(query)
    if decision.action == MemoryAction.REPLAY:
        assert decision.response is not None
        return decision.action, decision.response

    if decision.action not in (MemoryAction.NONE, MemoryAction.VERIFY):
        raise ValueError("This example only handles NONE, REPLAY, and VERIFY")

    # Both a miss and a flagged answer need a fresh check before we save or use it.
    confirmed = current_answers[query]
    memory.remember(
        query=query,
        response=confirmed,
        type=MemoryType.FACT,
        supersedes=decision.memory.id if decision.memory is not None else None,
    )
    return decision.action, confirmed


def main() -> None:
    current_answers = {
        "Where is the password reset page?": "Settings > Security",
        "What is the API rate limit?": "200 requests per minute",
    }
    with TemporaryDirectory() as directory:
        memory = Memory(persist_dir=directory, enable_embeddings=False)
        try:
            query = "Where is the password reset page?"
            first = answer(memory, query, current_answers)
            second = answer(memory, query, current_answers)
            assert first == (MemoryAction.NONE, "Settings > Security")
            assert second == (MemoryAction.REPLAY, "Settings > Security")
            print(f"{first[0].name}: {first[1]}")
            print(f"{second[0].name}: {second[1]}")

            # An imported answer may be out of date, so it must be checked.
            query = "What is the API rate limit?"
            memory.remember(
                query=query,
                response="100 requests per minute",
                type=MemoryType.FACT,
                requires_verification=True,
            )
            checked = answer(memory, query, current_answers)
            replayed = answer(memory, query, current_answers)
            assert checked == (MemoryAction.VERIFY, "200 requests per minute")
            assert replayed == (MemoryAction.REPLAY, "200 requests per minute")
            print(f"{checked[0].name}: {checked[1]}")
            print(f"{replayed[0].name}: {replayed[1]}")
        finally:
            memory.store.close()


if __name__ == "__main__":
    main()
