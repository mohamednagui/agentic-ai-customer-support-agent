
import os
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_FILE = (
    BASE_DIR / "knowledge_base" / "customer_support_faq.txt"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
SIMILARITY_THRESHOLD = 0.20
MAX_CHUNK_SIZE = 1800


# ==========================================
# RAG SERVICE
# ==========================================

class RAGService:

    def __init__(self):
        self.model = None
        self.chunks = []
        self.index = None
        self.file_modified_time = None

    def load_model(self):
        if self.model is None:
            print("Loading embedding model...")
            self.model = SentenceTransformer(EMBEDDING_MODEL)
            print("Embedding model loaded successfully.")

    def _split_text_to_size(self, text, max_size):
        if max_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        pieces = []
        remaining = text

        while len(remaining) > max_size:
            split_at = remaining.rfind(" ", 0, max_size)

            if split_at <= 0:
                split_at = max_size
            else:
                # Keep the boundary space in the previous piece so joining
                # the pieces reproduces the source text exactly.
                split_at += 1

            pieces.append(remaining[:split_at])
            remaining = remaining[split_at:]

        if remaining:
            pieces.append(remaining)

        return pieces

    def split_knowledge_base(self, text):
        """
        Group paragraphs under their section headings and keep every
        resulting chunk within MAX_CHUNK_SIZE characters.
        """

        # FAQ headings are surrounded by standalone lines of '=' characters.
        # Those dividers otherwise join with the heading into one paragraph,
        # preventing the existing heading detector from recognizing sections.
        text = re.sub(r"(?m)^\s*={4,}\s*$", "", text)

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", text)
            if paragraph.strip()
        ]

        sections = []
        current_section = []

        for paragraph in paragraphs:

            is_heading = bool(
                re.match(
                    r"^(?:\d+\.\s+.+|[A-Z][A-Z\s&/-]{3,})$",
                    paragraph.strip()
                )
            )

            if is_heading and current_section:
                sections.append("\n\n".join(current_section))
                current_section = [paragraph]

            else:
                current_section.append(paragraph)

        if current_section:
            sections.append("\n\n".join(current_section))

        chunks = []

        for section in sections:

            if len(section) <= MAX_CHUNK_SIZE:
                chunks.append(section)
                continue

            lines = section.split("\n\n")
            heading = lines[0]
            content_parts = lines[1:]
            heading_prefix = heading + "\n\n"

            # If the heading itself leaves no room for paragraph text,
            # split the section as-is. This preserves all text and the
            # configured size bound for unusually small chunk limits.
            if len(heading_prefix) >= MAX_CHUNK_SIZE:
                chunks.extend(
                    self._split_text_to_size(section, MAX_CHUNK_SIZE)
                )
                continue

            content_limit = MAX_CHUNK_SIZE - len(heading_prefix)
            current_chunk = heading

            for part in content_parts:

                if len(part) > content_limit:
                    if current_chunk != heading:
                        chunks.append(current_chunk)

                    chunks.extend(
                        heading_prefix + piece
                        for piece in self._split_text_to_size(
                            part,
                            content_limit,
                        )
                    )
                    current_chunk = heading
                    continue

                candidate = current_chunk + "\n\n" + part

                if len(candidate) <= MAX_CHUNK_SIZE:
                    current_chunk = candidate
                    continue

                if current_chunk != heading:
                    chunks.append(current_chunk)

                current_chunk = heading_prefix + part

            if current_chunk != heading:
                chunks.append(current_chunk)
            elif not content_parts:
                chunks.append(heading)

        return chunks
    def load_knowledge_base(self):

        if not KNOWLEDGE_FILE.exists():
            raise FileNotFoundError(
                f"Knowledge base not found: {KNOWLEDGE_FILE}"
            )

        text = KNOWLEDGE_FILE.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            raise ValueError("Knowledge base is empty.")

        self.chunks = self.split_knowledge_base(text)

        if not self.chunks:
            raise ValueError("No usable text chunks found.")

        self.file_modified_time = os.path.getmtime(
            KNOWLEDGE_FILE
        )

        print(
            f"Loaded {len(self.chunks)} knowledge chunks."
        )

    def build_vector_index(self):

        self.load_model()

        if not self.chunks:
            self.load_knowledge_base()

        print("Creating embeddings...")

        embeddings = self.model.encode(
            self.chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        print("FAISS vector index created successfully.")

    def reload_if_changed(self):

        if not KNOWLEDGE_FILE.exists():
            raise FileNotFoundError(
                f"Knowledge base not found: {KNOWLEDGE_FILE}"
            )

        current_modified_time = os.path.getmtime(
            KNOWLEDGE_FILE
        )

        if (
            self.index is None
            or self.file_modified_time != current_modified_time
        ):
            self.load_knowledge_base()
            self.build_vector_index()

    def retrieve(self, query, top_k=TOP_K):

        if not isinstance(query, str) or not query.strip():
            return []

        self.reload_if_changed()

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        number_of_results = min(
            top_k,
            len(self.chunks)
        )

        scores, indices = self.index.search(
            query_embedding,
            number_of_results
        )

        results = []

        for score, chunk_index in zip(
            scores[0],
            indices[0]
        ):

            if chunk_index < 0:
                continue

            score = float(score)

            if score < SIMILARITY_THRESHOLD:
                continue

            results.append({
                "text": self.chunks[chunk_index],
                "score": score
            })

        return results

    def get_context(self, query, top_k=TOP_K):

        results = self.retrieve(query, top_k)

        if not results:
            return ""

        return "\n\n".join(
            result["text"]
            for result in results
        )


# ==========================================
# SHARED INSTANCE
# ==========================================

rag_service = RAGService()


def retrieve_knowledge(query, top_k=TOP_K):
    return rag_service.retrieve(query, top_k)


def get_knowledge_context(query, top_k=TOP_K):
    return rag_service.get_context(query, top_k)


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    questions = [
        "Does requesting a refund mean that my money has been transferred?",
        "Does submitting a refund request guarantee approval or a specific refund date?",
        "What are the conditions for requesting a refund?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("Question:")
        print(question)

        results = retrieve_knowledge(question)

        print("\nRetrieved knowledge:")

        if not results:
            print("No relevant information found.")
            continue

        for number, result in enumerate(results, start=1):

            print(f"\nResult {number}")
            print(f"Similarity: {result['score']:.3f}")
            print(result["text"])
