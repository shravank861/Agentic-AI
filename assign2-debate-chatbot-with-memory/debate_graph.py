# Assign 2 — multi-agent debate (LangGraph) + Chroma memory from past debates

from __future__ import annotations

import operator
import os
import uuid
from pathlib import Path
from collections.abc import Sequence
from typing import Annotated, Any, Iterator, Literal, TypedDict, cast

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import StreamMode
from pydantic import SecretStr

# folder where chroma sqlite + index files live (same dir as this file)
AssignmentDir = Path(__file__).resolve().parent
CHROMA_DIR = AssignmentDir / "chroma_db"
ROUNDS = ("opening", "rebuttal", "closing")
# what we pass to app.stream() in the notebook — status lines + per-node updates
DEFAULT_STREAM_MODES: list[StreamMode] = ["custom", "updates"]


def _ollama_llm() -> ChatOpenAI:
    # Ollama exposes an OpenAI-compatible API on localhost (from class setup notes)
    return ChatOpenAI(
        model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.1"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        api_key=SecretStr("ollama"),  # not a real key, just satisfies the client
        temperature=0.7,
    )


def make_llm() -> ChatOpenAI:
    # Sticking with Ollama — my .env has OPENAI_API_KEY but hit 429 (no credits)
    return _ollama_llm()


def make_embeddings():
    # DeterministicFakeEmbedding = no API calls; good enough to wire up Chroma for the demo
    # (real assignment extension would use OpenAI or Ollama embeddings)
    return DeterministicFakeEmbedding(size=384)


def get_debate_vectorstore():
    embeddings = make_embeddings()
    try:
        from langchain_community.vectorstores import Chroma

        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name="debate_archive",
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR),
        )
    except ImportError as exc:
        raise ImportError(
            "Chroma requires chromadb. Install with: pip install chromadb"
        ) from exc


class DebateStateTyped(TypedDict):
    topic: str
    round_index: int
    # operator.add = LangGraph appends each node's list instead of overwriting transcript
    transcript: Annotated[list[str], operator.add]
    retrieved_memory: str
    pro_last: str
    con_last: str
    pro_points: str
    con_points: str
    verdict: str
    word_limit: int


def _status(line: str) -> None:
    # pushes to stream_mode="custom" when you call app.stream(...)
    # wrapped in try/except because get_stream_writer fails if you only use invoke()
    try:
        writer = get_stream_writer()
        writer({"status": line})
    except Exception:
        pass


def retrieve_past_debates(state: DebateStateTyped) -> dict[str, Any]:
    # RAG step: similar debates become hidden context for pro/con (not shown in transcript)
    _status("Moderator: searching past debates in vector DB…")
    vs = get_debate_vectorstore()
    hits = vs.similarity_search(state["topic"], k=2)
    if not hits:
        return {"retrieved_memory": "No similar past debates."}
    blocks = []
    for doc in hits:
        blocks.append(doc.page_content[:1200])
    memory = (
        "Past debates (do NOT repeat these points; build new arguments):\n\n"
        + "\n---\n".join(blocks)
    )
    return {"retrieved_memory": memory}


def _round_label(idx: int) -> str:
    return ROUNDS[idx] if 0 <= idx < len(ROUNDS) else "final"


def pro_agent(state: DebateStateTyped) -> dict[str, Any]:
    llm = make_llm()
    rnd = _round_label(state["round_index"])
    _status(f"Pro Agent is arguing ({rnd})…")
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the PRO debater. Max {word_limit} words. Round: {round_name}.\n"
                "Hidden context from past debates:\n{retrieved_memory}\n"
                "Opponent's last argument:\n{con_last}",
            ),
            ("human", "Debate topic: {topic}\nGive your {round_name} statement."),
        ]
    )
    text = (
        prompt | llm
    ).invoke(
        {
            "topic": state["topic"],
            "round_name": rnd,
            "word_limit": state["word_limit"],
            "retrieved_memory": state.get("retrieved_memory", ""),
            "con_last": state.get("con_last") or "(none yet)",
        }
    ).content
    line = f"[PRO/{rnd}] {text}"
    # only return fields this node changes — graph merges into full state
    return {
        "pro_last": text,
        "transcript": [line],
        "pro_points": state.get("pro_points", "") + f"\n{rnd}: {text}",
    }


def con_agent(state: DebateStateTyped) -> dict[str, Any]:
    llm = make_llm()
    rnd = _round_label(state["round_index"])
    _status(f"Con Agent is rebutting ({rnd})…")
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the CON debater. Max {word_limit} words. Round: {round_name}.\n"
                "Hidden context from past debates:\n{retrieved_memory}\n"
                "Opponent's last argument:\n{pro_last}",
            ),
            ("human", "Debate topic: {topic}\nGive your {round_name} statement."),
        ]
    )
    text = (
        prompt | llm
    ).invoke(
        {
            "topic": state["topic"],
            "round_name": rnd,
            "word_limit": state["word_limit"],
            "retrieved_memory": state.get("retrieved_memory", ""),
            "pro_last": state.get("pro_last", ""),
        }
    ).content
    line = f"[CON/{rnd}] {text}"
    return {
        "con_last": text,
        "transcript": [line],
        "con_points": state.get("con_points", "") + f"\n{rnd}: {text}",
    }


def moderator_between_rounds(state: DebateStateTyped) -> dict[str, Any]:
    # not an LLM — just bumps round_index so pro/con run again with next round name
    next_idx = state["round_index"] + 1
    next_name = _round_label(next_idx)
    _status(f"Moderator: {next_name} round is next")
    return {"round_index": next_idx}


def moderator_verdict(state: DebateStateTyped) -> dict[str, Any]:
    llm = make_llm()
    _status("Moderator: delivering verdict…")
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a debate moderator. Summarize key pro/con points and declare a verdict "
                "(Pro wins, Con wins, or Draw) with 2-3 sentences of reasoning. Max 150 words.",
            ),
            (
                "human",
                "Topic: {topic}\n\nTranscript:\n{transcript}",
            ),
        ]
    )
    verdict = (
        prompt | llm
    ).invoke(
        {
            "topic": state["topic"],
            "transcript": "\n".join(state.get("transcript", [])),
        }
    ).content
    return {"verdict": verdict, "transcript": [f"[MODERATOR/verdict] {verdict}"]}


def persist_debate(state: DebateStateTyped) -> dict[str, Any]:
    # write a short summary doc so the *next* debate on a similar topic can retrieve it
    _status("Saving debate summary to Chroma…")
    vs = get_debate_vectorstore()
    summary = (
        f"Topic: {state['topic']}\n"
        f"Key PRO points:{state.get('pro_points','')}\n"
        f"Key CON points:{state.get('con_points','')}\n"
        f"Outcome: {state.get('verdict','')}"
    )
    vs.add_documents(
        [
            Document(
                page_content=summary,
                metadata={"topic": state["topic"], "debate_id": str(uuid.uuid4())},
            )
        ]
    )
    return {"saved_to_chroma": True}


def route_after_con(state: DebateStateTyped) -> Literal["moderator_between", "moderator_verdict"]:
    # round_index 0=opening, 1=rebuttal, 2=closing — after closing's con, go to verdict
    if state["round_index"] >= len(ROUNDS) - 1:
        return "moderator_verdict"
    return "moderator_between"


def build_debate_graph():
    graph = StateGraph(DebateStateTyped)
    graph.add_node("retrieve", retrieve_past_debates)
    graph.add_node("pro", pro_agent)
    graph.add_node("con", con_agent)
    graph.add_node("moderator_between", moderator_between_rounds)
    graph.add_node("moderator_verdict", moderator_verdict)
    graph.add_node("persist", persist_debate)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "pro")
    graph.add_edge("pro", "con")
    graph.add_conditional_edges("con", route_after_con)
    graph.add_edge("moderator_between", "pro")  # loop back for next round
    graph.add_edge("moderator_verdict", "persist")
    graph.add_edge("persist", END)
    return graph.compile()


def debate_graph_mermaid() -> str:
    # handy for pasting into the notebook / assignment screenshot
    return build_debate_graph().get_graph().draw_mermaid()


def initial_state(topic: str, word_limit: int = 120) -> DebateStateTyped:
    return {
        "topic": topic.strip(),
        "round_index": 0,
        "transcript": [],
        "retrieved_memory": "",
        "pro_last": "",
        "con_last": "",
        "pro_points": "",
        "con_points": "",
        "verdict": "",
        "word_limit": word_limit,
    }


def stream_debate(
    topic: str,
    word_limit: int = 120,
    stream_mode: Sequence[StreamMode] | None = None,
) -> Iterator[tuple[str, Any]]:
    app = build_debate_graph()
    modes: Sequence[StreamMode] = stream_mode or DEFAULT_STREAM_MODES
    events = app.stream(initial_state(topic, word_limit), stream_mode=modes)
    # with 2+ stream modes each item is (mode_name, payload) — cast keeps pyright quiet
    yield from cast(Iterator[tuple[str, Any]], events)


def run_debate(topic: str, word_limit: int = 120) -> DebateStateTyped:
    # same graph, but wait until the end and return final state (no streaming)
    app = build_debate_graph()
    return cast(DebateStateTyped, app.invoke(initial_state(topic, word_limit)))