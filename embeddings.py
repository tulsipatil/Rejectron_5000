import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss

# Global variables
model = None
index = None
metadata = []

INDEX_PATH = "resume_index.faiss"
METADATA_PATH = "resume_metadata.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def get_model():
    """Get or initialize the sentence transformer model."""
    global model
    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL)
    return model

def chunk_text(text, max_tokens=200):
    """
    Split text into chunks of approximately max_tokens words.
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), max_tokens):
        chunk = ' '.join(words[i:i + max_tokens])
        if chunk.strip():
            chunks.append(chunk)
    
    return chunks

def build_embeddings(sections, combined_text):
    """
    Build embeddings for resume sections and store in FAISS index.
    
    Args:
        sections: OrderedDict of section_name -> content
        combined_text: Full resume text
    """
    global index, metadata
    
    model = get_model()
    
    # Prepare chunks with metadata
    chunks = []
    metadata = []
    
    # Add full resume as first chunk
    chunks.append(combined_text[:1000])  # First 1000 chars as overview
    metadata.append({
        "section": "Overview",
        "chunk_id": 0,
        "text": combined_text[:1000]
    })
    
    chunk_id = 1
    
    # Process each section
    for section_name, content in sections.items():
        section_chunks = chunk_text(content, max_tokens=200)
        
        for chunk in section_chunks:
            chunks.append(chunk)
            metadata.append({
                "section": section_name,
                "chunk_id": chunk_id,
                "text": chunk
            })
            chunk_id += 1
    
    # Generate embeddings
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype('float32'))
    
    # Save to disk
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Created embeddings for {len(chunks)} chunks")

def load_or_create_index():
    """Load existing index or return None if not found."""
    global index, metadata
    
    if Path(INDEX_PATH).exists() and Path(METADATA_PATH).exists():
        index = faiss.read_index(INDEX_PATH)
        with open(METADATA_PATH, 'r') as f:
            metadata = json.load(f)
        return True
    return False

def search_similar(query, k=5):
    """
    Search for k most similar chunks to the query.
    
    Args:
        query: Search query string
        k: Number of results to return
        
    Returns:
        List of dicts with section, text, and similarity score
    """
    global index, metadata
    
    if index is None:
        if not load_or_create_index():
            raise ValueError("No index found. Please build embeddings first.")
    
    model = get_model()
    
    # Encode query
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    # Search
    distances, indices = index.search(query_embedding.astype('float32'), k)
    
    # Prepare results
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(metadata):
            result = metadata[idx].copy()
            result['score'] = float(distances[0][i])
            results.append(result)
    
    return results

def get_relevant_context(query, k=5):
    """
    Get relevant context for a query as formatted string.
    """
    results = search_similar(query, k=k)
    
    context_parts = []
    seen_sections = set()
    
    for result in results:
        section = result['section']
        text = result['text']
        
        # Add section header only once
        if section not in seen_sections:
            context_parts.append(f"\n--- {section} ---")
            seen_sections.add(section)
        
        context_parts.append(text)
    
    return "\n\n".join(context_parts)

# Test function
if __name__ == "__main__":
    # Example test
    sample_sections = {
        "Experience": "Senior Developer at Tech Corp. Led team of 5 developers. Improved system performance by 40%.",
        "Education": "BS Computer Science, State University, 2018",
        "Skills": "Python, JavaScript, React, Node.js, AWS"
    }
    
    sample_combined = "Senior Developer with experience in Python, JavaScript, React. BS Computer Science."
    
    print("Building embeddings...")
    build_embeddings(sample_sections, sample_combined)
    
    print("\nTesting search...")
    results = search_similar("What programming languages?", k=3)
    for r in results:
        print(f"Section: {r['section']}, Score: {r['score']:.4f}")
        print(f"Text: {r['text'][:100]}...")
