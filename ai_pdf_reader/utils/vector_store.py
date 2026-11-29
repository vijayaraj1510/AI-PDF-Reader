import faiss
import numpy as np

dimension = 1536

index = faiss.IndexFlatL2(dimension)

stored_chunks = []

def store_embeddings(chunks, embeddings):

    global stored_chunks

    vectors = np.array(embeddings).astype("float32")

    index.add(vectors)

    stored_chunks.extend(chunks)

def search_query(query_embedding, top_k=3):

    query_vector = np.array([query_embedding]).astype("float32")

    distances, indices = index.search(query_vector, top_k)

    results = []

    for idx in indices[0]:
        results.append(stored_chunks[idx])

    return results, distances[0]