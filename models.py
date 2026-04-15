from pydantic import BaseModel
from typing import List, Optional


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    retrieved_chunks: List[str]
    latency_ms: float


class UploadResponse(BaseModel):
    message: str
    filename: str


class StatusResponse(BaseModel):
    status: str
    message: Optional[str] = None
