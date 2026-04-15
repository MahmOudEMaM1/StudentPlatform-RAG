from qdrant_client import QdrantClient
from app.core.config import settings

class QdrantRepository:
    def __init__(self):
        self.client = QdrantClient(
            url=settings.QDRANT_URL, 
            api_key=settings.QDRANT_API_KEY
            )
        self.collection_name = settings.COLLECTION_NAME

    def search_similar_chunks(self, query_vector: list, limit: int = 3):
        try:
            results = self.client.query_points(
                collection_name = self.collection_name,
                query = query_vector,
                limit = limit,
                with_payload=True
            )
            return results.points
        except Exception as e:
            print(f"Database Search Error: {e}")
            return []