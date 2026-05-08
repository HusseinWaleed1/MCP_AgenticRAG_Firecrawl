"""
LangGraph agentic RAG — replaces FastMCP server.

The agent decides which tool(s) to call based on the user query:
  • rag_search     → Chroma local vector DB (ML FAQ)
  • web_search     → Firecrawl live web search
"""

import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from backend.src.rag.vector_store import ChromaVDB
from backend.src.rag.faq_data import seed_collection
from backend.src.utils.firecrawl_search import firecrawl_search

load_dotenv()

# ---------------------------------------------------------------------------
# Shared vector DB (seeded once at import time)
# ---------------------------------------------------------------------------

_vdb = ChromaVDB()
seed_collection(_vdb)

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


@tool
def rag_search(query: str) -> str:
    """
    Retrieve the most relevant documents from the local machine learning FAQ
    vector database. Use this when the user's question is about ML concepts,
    best practices, model training, evaluation, or data preprocessing.
    """
    if not isinstance(query, str) or not query.strip():
        return "Error: query must be a non-empty string."
    results = _vdb.search(query, top_k=3)
    if not results:
        return "No relevant documents found in the local database."
    return "\n\n---\n\n".join(results)


@tool
def web_search(query: str) -> str:
    """
    Search the web for up-to-date or general information using Firecrawl.
    Use this when the user's question is not about ML specifically, or when
    the local database is unlikely to have a relevant answer.
    """
    if not isinstance(query, str) or not query.strip():
        return "Error: query must be a non-empty string."
    try:
        results = firecrawl_search(query, limit=5)
    except Exception as e:
        return f"Web search failed: {e}"
    if not results:
        return "No web results found."
    return "\n\n---\n\n".join(results[:5])


TOOLS = [rag_search, web_search]

# ---------------------------------------------------------------------------
# LangGraph state & graph
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _build_llm():
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    ).bind_tools(TOOLS)


def _agent_node(state: AgentState):
    llm = _build_llm()
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def _should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


def build_graph() -> StateGraph:
    tool_node = ToolNode(TOOLS)
    graph = StateGraph(AgentState)
    graph.add_node("agent", _agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


# Compiled graph (singleton)
_graph = build_graph()


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------


#def run_agent(query: str) -> str:
    #"""Run the agentic RAG pipeline and return the final answer string."""
    #result = _graph.invoke({"messages": [HumanMessage(content=query)]})
    #last: BaseMessage = result["messages"][-1]
    #return last.content if isinstance(last.content, str) else str(last.content)

def run_agent(query: str) -> tuple[str, list[str]]:
    result = _graph.invoke({"messages": [HumanMessage(content=query)]})
    
    # استخرج أسماء الـ tools اللي اتاستخدمت
    tools_used = []
    for msg in result["messages"]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                name = tc["name"]
                if name not in tools_used:
                    tools_used.append(name)
    
    last: BaseMessage = result["messages"][-1]
    answer = last.content if isinstance(last.content, str) else str(last.content)
    return answer, tools_used