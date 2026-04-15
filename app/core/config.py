import os
from dotenv import load_dotenv
load_dotenv()

class Settings:
    COHERE_API_KEY = os.getenv("COHERE_API_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    COLLECTION_NAME = "student_books_collection"
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
    INPUT_TYPE = os.getenv("INPUT_TYPE")
    LLM_MODEL = os.getenv("LLM_MODEL")

settings = Settings()