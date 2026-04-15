from fastapi import APIRouter, HTTPException
from app.schemas.chat_schema import QueryRequest, QueryResponse
from app.services.rag_service import RagService

# router instance
router = APIRouter()

# service 
rag_service = RagService()

# endpoint

@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        response = rag_service.generate_answer(
            question= request.question,
            top_k= request.top_k,
            chat_history=request.chat_history
        )
        return response
    except Exception as e:
        print(f"API Route Error: {e}")
        # Return a clean 500 error to the Frontend if something crashes
        raise HTTPException(status_code=500, detail="Internal Server Error processing your request.")