"""
FastAPI routes — thin HTTP wrapper around the LangGraph agent.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.src.agent.graph import run_agent

router = APIRouter(prefix="/api", tags=["agent"])


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")


class QueryResponse(BaseModel):
    answer: str
    query: str
    tools_used: list[str] = []


@router.post("/query", response_model=QueryResponse)
async def query_agent(body: QueryRequest):
    try:
        answer, tools_used = run_agent(body.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return QueryResponse(answer=answer, query=body.query, tools_used=tools_used)


@router.get("/health")
async def health():
    return {"status": "ok"}