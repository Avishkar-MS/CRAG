"""Pydantic request/response schemas for the CRAG API."""
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")


class QueryResponse(BaseModel):
    answer: str
    web_searched: bool = False
    sources: list[str] = []
