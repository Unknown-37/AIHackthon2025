from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class IngestRequest(BaseModel):
    input_dir: str
    index_dir: str

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = 5
    temperature: float = 0.0

class Citation(BaseModel):
    doc_id: str
    page: int
    score: float
    snippet: str

class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]
    clarification_needed: bool = False
    redaction_applied: bool = False
    used_fallback: bool = False
    meta: Dict[str, Any] = {}
