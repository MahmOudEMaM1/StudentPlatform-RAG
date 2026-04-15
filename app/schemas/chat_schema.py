from pydantic import BaseModel, Field
from typing import List

#LLM User Message
class Message(BaseModel):
    role: str = Field(...)
    content: str = Field(...)

# Front-end request
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2 )
    top_k: int = Field(default=3)
    chat_history: List[Message] = Field(default_factory=list)

# Reference object to retrieve
class Reference(BaseModel):
    source_book: str
    page_number: int
    text_snippet: str

# reslult
class QueryResponse(BaseModel):
    answer: str
    references: List[Reference]