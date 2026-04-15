import fitz  
import os
from dotenv import load_dotenv

# Load API keys
load_dotenv()

# Mute PyMuPDF harmless warnings for a clean production console
fitz.TOOLS.mupdf_display_errors(False)

def chunk_text(text, chunk_size=1000, overlap=200):
    """
    Splits text into chunks of `chunk_size` characters with an `overlap`.
    It tries to split at natural boundaries like newlines or periods if possible.
    """
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        
        # If we are not at the end of the text, try to find a natural break (period or newline)
        if end < text_length:
            # Look for a newline or period within the overlap window to avoid cutting sentences mid-way
            split_point = text.rfind('\n', start, end)
            if split_point == -1 or split_point < end - overlap:
                split_point = text.rfind('. ', start, end)
            
            # If a valid break is found, adjust the end point
            if split_point != -1 and split_point > start + (chunk_size // 2):
                end = split_point + 1 # Include the punctuation
        
        # Extract the chunk and strip extra spaces
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Move the start pointer back by the overlap amount for the next chunk
        start = end - overlap
        
    return chunks

def extract_and_chunk_pdfs(data_folder):
    chunked_documents = []
    
    if not os.path.exists(data_folder):
        print(f"Error: Folder '{data_folder}' does not exist!")
        return chunked_documents

    for filename in os.listdir(data_folder):
        if filename.endswith('.pdf'):
            file_path = os.path.join(data_folder, filename)
            print(f"Processing and chunking book: {filename}...")

            doc = fitz.open(file_path)

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text("text").strip()

                if text:
                    # Pass the page text to our smart chunking function
                    page_chunks = chunk_text(text, chunk_size=1000, overlap=200)
                    
                    # Store each chunk as a separate entity with its specific metadata
                    for i, chunk in enumerate(page_chunks):
                        chunked_documents.append({
                            "text": chunk,
                            "metadata": {
                                "source": filename,
                                "page_number": page_num + 1,
                                "chunk_id": i + 1 # Useful for debugging or sorting later
                            }
                        })
                        
            print(f"Finished {filename}: Generated {len(chunked_documents)} total chunks.")
            
    return chunked_documents

# Test the execution
if __name__ == "__main__":
    folder_path = "../data"
    
    # Run the new pipeline
    docs = extract_and_chunk_pdfs(folder_path)
    
    if docs:
        print(f"\nTotal logical chunks created: {len(docs)}")
        print("\n--- Sample: Chunk 1 ---")
        print(f"Metadata: {docs[0]['metadata']}")
        print(f"Text: {docs[0]['text'][:200]}...") # Print first 200 chars
        
        if len(docs) > 1:
            print("\n--- Sample: Chunk 2 (Notice the Overlap if any) ---")
            print(f"Metadata: {docs[1]['metadata']}")
            print(f"Text: {docs[1]['text'][:200]}...")