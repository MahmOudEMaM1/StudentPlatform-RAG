from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routers import chat

# 1. Initialize FastAPI Application
app = FastAPI(
    title="StudentPlatform RAG API", 
    description="A production-ready RAG API using Clean Architecture",
    version="1.0"
)

# 2. Setup CORS (Cross-Origin Resource Sharing)
# This is crucial so your React/Angular frontend can call this API without browser blocks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace "*" with your exact frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Register the Routers
# We add a prefix '/api/v1' for versioning our API
app.include_router(chat.router, prefix="/api/v1", tags=["Chat & QA"])

# 4. Root Endpoint (Health Check)
@app.get("/")
def root():
    return {
        "status": "Online", 
        "message": "Welcome to StudentPlatform RAG API. Visit /docs to test the endpoints."
    }