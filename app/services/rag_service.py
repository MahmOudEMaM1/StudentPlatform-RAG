import cohere
from groq import Groq
from app.core.config import settings
from app.repositories.qdrant_repo import QdrantRepository
from app.schemas.chat_schema import Reference, QueryResponse

class RagService:
    def __init__(self):
        self.cohere_client = cohere.Client(settings.COHERE_API_KEY)
        self.groq_client = Groq(api_key=settings.GROQ_API_KEY)
        self.db_repo = QdrantRepository()
        self.emb_model = settings.EMBEDDING_MODEL
        self.input_type = settings.INPUT_TYPE
        self.llm_model = settings.LLM_MODEL

    def generate_answer(self, question: str, top_k: int = 3, chat_history: list = [])-> QueryResponse:
        # Step 1: Convert User Question to Vector (Embedding)
        embed_response = self.cohere_client.embed(
            texts=[question],
            model=self.emb_model,
            input_type=self.input_type
        )
        query_vector = embed_response.embeddings[0]
        # Step 2: Retrieve Similar Chunks from Vector DB
        search_results = self.db_repo.search_similar_chunks(query_vector=query_vector, limit=top_k)
        if not search_results:
            return QueryResponse(
                answer="I could not find relevant information in the provided books.", 
                references=[]
            )
        
        # Step 3: Prepare the Context and References for the LLM
        context_text = ""
        references = []
        for idx, result in enumerate(search_results):
            payload = result.payload
            chunk_text = payload.get("text", "")
            metadata = payload.get("metadata", {})
            source_file = metadata.get("source", "Unknown")
            source_name_clean = source_file.replace(".pdf", "")
            # Add to the context string that the LLM will read
            context_text += f"\n[Reference {idx + 1}]:\n{chunk_text}\n"
            # Add to the structured references list that the Frontend will display
            references.append(Reference(
                source_book=source_name_clean,
                page_number=metadata.get("page_number", 0),
                text_snippet=chunk_text[:150] + "..." # A small preview snippet
            ))
        
        # Step 4: Construct the Prompt and Call the LLM (Generation)
        system_prompt = (
            "You are a helpful and academic teaching assistant. "
            "Answer the user's question based ONLY on the provided context below. "
            "Use the conversation history if the user's question refers to previous topics. "
            "If the answer is not in the context, politely say that you cannot find the answer in the provided books. "
            "Always answer in the same language as the user's question (Arabic or English). "
            "CRITICAL RULE: DO NOT mention 'Reference', 'Source', or context numbers in your answer (e.g., never say 'According to Reference 1'). Just provide the direct answer cleanly.\n\n"
            "your responce shoud be structure in points or numbers"
            f"CONTEXT:\n{context_text}"
        )

        messages = [{"role": "system", "content": system_prompt}]
        for msg in chat_history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": question})

        try:
            chat_completion = self.groq_client.chat.completions.create(
               messages=messages,
               model=self.llm_model,
               temperature=0.3
            ) 
            final_answer = chat_completion.choices[0].message.content

        except Exception as e:
            print(f"LLM Generation Error: {e}")
            final_answer = "Sorry, an error occurred while generating the answer."

        return QueryResponse(answer=final_answer, references=references)

