"""
Unit tests for the LangGraph orchestration logic in backend/agent.py:
should_continue (routing), ensure_final (format guardrail), and
agent_node (the LLM call + memory-context wiring).

The LLM itself is always mocked here (`backend.agent.llm_with_tools.invoke`)
so these tests are fast, deterministic, and never call OpenAI.
"""

from langchain_core.messages import AIMessage, HumanMessage

from backend.agent import (
    should_continue, ensure_final, agent_node, force_final, SIGNAL_RE, MAX_ITERATIONS,
)


def make_state(messages, iterations=0, ticker="AAPL"):
    return {"messages": messages, "ticker": ticker, "iterations": iterations}


class TestShouldContinue:
    def test_routes_to_tools_when_tool_calls_present(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"name": "PriceTool", "args": {"ticker": "AAPL"}, "id": "1"}],
        )
        state = make_state([msg], iterations=1)

        assert should_continue(state) == "tools"

    def test_routes_to_end_when_no_tool_calls(self):
        msg = AIMessage(content="Final Signal: HOLD")
        state = make_state([msg], iterations=1)

        assert should_continue(state) == "end"

    def test_full_workflow_fits_in_the_budget(self):
        # Price, Sentiment, Quant, RAG, SimilarCase called one per turn = 5 tool rounds
        msg = AIMessage(
            content="",
            tool_calls=[{"name": "SimilarCaseTool", "args": {}, "id": "5"}],
        )
        state = make_state([msg], iterations=5)

        assert should_continue(state) == "tools"

    def test_forces_final_answer_at_budget_with_pending_tool_calls(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"name": "PriceTool", "args": {}, "id": "1"}],
        )
        state = make_state([msg], iterations=MAX_ITERATIONS)

        assert should_continue(state) == "force_final"


class TestForceFinal:
    def test_asks_llm_without_tools_and_drops_dangling_tool_call(self, monkeypatch):
        captured = {}

        def fake_invoke(messages):
            captured["messages"] = messages
            return AIMessage(content="Final Signal: HOLD\nConfidence: LOW\nReasoning:\n- budget\n")

        monkeypatch.setattr("backend.agent.llm", _FakeLLM(fake_invoke))

        dangling = AIMessage(content="", tool_calls=[{"name": "PriceTool", "args": {}, "id": "9"}])
        state = make_state([HumanMessage(content="Ticker: AAPL."), dangling], iterations=MAX_ITERATIONS)
        result = force_final(state)

        sent = captured["messages"]
        assert dangling not in sent
        assert "Tool budget reached" in sent[-1].content
        assert SIGNAL_RE.search(result["messages"][-1].content)


class TestEnsureFinal:
    def test_appends_hold_fallback_when_signal_missing(self):
        msg = AIMessage(content="The stock looks interesting but risky.", id="msg-1")
        state = make_state([msg])

        result = ensure_final(state)
        fixed = result["messages"][-1]

        assert SIGNAL_RE.search(fixed.content)
        assert "Final Signal: HOLD" in fixed.content
        # same id, so add_messages replaces the message instead of appending a copy
        assert fixed.id == msg.id

    def test_leaves_content_unchanged_when_signal_already_present(self):
        original = "Final Signal: BUY\nConfidence: HIGH\nReasoning:\n- strong RSI\n"
        msg = AIMessage(content=original)
        state = make_state([msg])

        result = ensure_final(state)

        # nothing to fix: no state update, so the message history is not duplicated
        assert result == {}
        assert msg.content == original


class _FakeLLM:
    """
    Stand-in for `llm_with_tools`.

    In recent langchain-core versions, `llm.bind_tools(...)` returns a
    pydantic-model-backed RunnableBinding that rejects
    `monkeypatch.setattr(obj, "invoke", fn)` on the *instance* (pydantic
    only allows setting declared fields). So instead of patching the
    `.invoke` attribute on the real object, we swap out the whole
    `backend.agent.llm_with_tools` module-level name for one of these.
    """

    def __init__(self, invoke_fn):
        self._invoke_fn = invoke_fn

    def invoke(self, messages):
        return self._invoke_fn(messages)


class TestAgentNode:
    def test_first_iteration_injects_memory_context_into_system_prompt(self, monkeypatch):
        captured = {}

        def fake_invoke(messages):
            captured["messages"] = messages
            return AIMessage(content="Final Signal: HOLD\nConfidence: LOW\nReasoning:\n- n/a\n")

        monkeypatch.setattr("backend.agent.llm_with_tools", _FakeLLM(fake_invoke))
        monkeypatch.setattr(
            "backend.agent.memory.format_for_prompt",
            lambda ticker=None, limit=5: "Past recommendations for AAPL:\n  - [2026-01-01] AAPL -> BUY: ...",
        )

        state = make_state([HumanMessage(content="Ticker: AAPL. Analyze it.")], iterations=0)
        result = agent_node(state)

        system_msg = captured["messages"][0]
        assert "Past recommendations for AAPL" in system_msg.content
        assert result["iterations"] == 1

    def test_later_iterations_do_not_re_fetch_memory(self, monkeypatch):
        calls = {"count": 0}

        def fake_format_for_prompt(ticker=None, limit=5):
            calls["count"] += 1
            return "should not be called"

        def fake_invoke(messages):
            return AIMessage(content="Final Signal: HOLD\nConfidence: LOW\nReasoning:\n- n/a\n")

        monkeypatch.setattr("backend.agent.llm_with_tools", _FakeLLM(fake_invoke))
        monkeypatch.setattr("backend.agent.memory.format_for_prompt", fake_format_for_prompt)

        state = make_state([HumanMessage(content="Ticker: AAPL. Analyze it.")], iterations=1)
        agent_node(state)

        assert calls["count"] == 0

    def test_llm_failure_produces_hold_fallback_response(self, monkeypatch):
        def broken_invoke(messages):
            raise RuntimeError("connection refused")

        monkeypatch.setattr("backend.agent.llm_with_tools", _FakeLLM(broken_invoke))
        monkeypatch.setattr(
            "backend.agent.memory.format_for_prompt",
            lambda ticker=None, limit=5: "No previous recommendations on record.",
        )

        state = make_state([HumanMessage(content="Ticker: AAPL. Analyze it.")], iterations=0)
        result = agent_node(state)

        content = result["messages"][-1].content
        assert "Final Signal: HOLD" in content
        assert "connection refused" in content
