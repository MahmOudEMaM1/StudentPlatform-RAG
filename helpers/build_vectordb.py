import os
import time
from dotenv import load_dotenv
import cohere
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Import the chunking function from the ingest script
from ingest_pdf import extract_and_chunk_pdfs

# 1. Setup Paths dynamically
# This gets the absolute path of the 'helpers' folder, then goes one level up to find 'data'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER = os.path.join(BASE_DIR, "data")
ENV_PATH = os.path.join(BASE_DIR, ".env")

# 2. Load API Keys
load_dotenv(dotenv_path=ENV_PATH)
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# 3. Initialize Clients
print("Initializing Cohere and Qdrant clients...")
cohere_client = cohere.Client(COHERE_API_KEY)
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
COLLECTION_NAME = "student_books_collection"
VECTOR_SIZE = 1024 # Dimension size for Cohere's multilingual model

# 4. Setup Qdrant Collection
if qdrant_client.collection_exists(COLLECTION_NAME):
    print(f"Deleting old collection '{COLLECTION_NAME}' to start fresh...")
    qdrant_client.delete_collection(COLLECTION_NAME)

print(f"Creating new Qdrant collection: '{COLLECTION_NAME}'...")
qdrant_client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
)

def index_chunks_to_qdrant(chunks, batch_size=40): # قللنا الباتش لـ 40 عشان نخف الضغط
    total_chunks = len(chunks)
    print(f"\nStarting embedding and indexing for {total_chunks} chunks...")
    
    current_point_id = 1 
    
    # We will use a while loop so we can retry the same batch if it fails
    i = 0
    while i < total_chunks:
        batch = chunks[i : i + batch_size]
        batch_texts = [chunk["text"] for chunk in batch]
        
        try:
            print(f"Embedding batch {i} to {i + len(batch)}...")
            
            # Call Cohere API
            response = cohere_client.embed(
                texts=batch_texts,
                model="embed-multilingual-v3.0",
                input_type="search_document"
            )
            embeddings = response.embeddings
            
            # Prepare points for Qdrant
            points = []
            for j, embedding in enumerate(embeddings):
                point = PointStruct(
                    id=current_point_id,
                    vector=embedding,
                    payload={
                        "text": batch[j]["text"],
                        "metadata": batch[j]["metadata"]
                    }
                )
                points.append(point)
                current_point_id += 1
                
            # Upload to Qdrant Vector DB
            qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            print(f"--> Upserted {len(points)} vectors successfully.")
            
            # If successful, move to the next batch
            i += batch_size
            time.sleep(3) # Small sleep between successful batches
            
        except Exception as e:
            error_message = str(e)
            print(f"Error encountered: {error_message}")
            
            # Check if it's a Rate Limit error (429)
            if "429" in error_message or "rate limit" in error_message.lower():
                print("Rate limit hit! Sleeping for 65 seconds to let the token limit reset...")
                time.sleep(65)
                print("Waking up and retrying the same batch...")
                # Notice we do NOT increment 'i' here, so the loop tries the exact same batch again
            else:
                print("Unknown error, skipping this batch.")
                i += batch_size # Skip only if it's not a rate limit issue

    print("\n==========================================")
    print("      Indexing Completed Successfully!      ")
    print("==========================================")

if __name__ == "__main__":
    # 1. Get the chunked documents
    print(f"Looking for PDFs in: {DATA_FOLDER}")
    all_chunks = extract_and_chunk_pdfs(DATA_FOLDER)
    
    if all_chunks:
        # 2. Embed and Index them
        index_chunks_to_qdrant(all_chunks)
    else:
        print("No chunks found. Make sure your PDFs are in the 'data' folder.")