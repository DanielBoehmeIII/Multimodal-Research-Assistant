"""
Embedding Module
Generates embeddings for text chunks and stores them in vector database.
"""

import os
from typing import List, Dict, Optional
import numpy as np
from chromadb import Client, Settings
from chromadb.config import Settings as ChromaSettings
import chromadb
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
try:
    from .extractor import PDFChunk, ExtractedPDF
except ImportError:
    from extractor import PDFChunk, ExtractedPDF

load_dotenv()


class Embedder:
    """Handles embedding generation and vector storage."""
    
    def __init__(
        self,
        embedding_model: str = "openai",
        vector_db: str = "chroma",
        persist_directory: str = "data/vector_db"
    ):
        """
        Initialize embedder.
        
        Args:
            embedding_model: "openai", "gemini", or "huggingface"
            vector_db: "chroma" or "faiss"
            persist_directory: Directory to persist vector database
        """
        self.embedding_model_type = embedding_model
        self.vector_db_type = vector_db
        self.persist_directory = persist_directory
        
        # Initialize embedding model
        self.embeddings = self._initialize_embeddings(embedding_model)
        
        # Initialize vector database
        if vector_db == "chroma":
            self.vector_db = self._initialize_chroma(persist_directory)
        elif vector_db == "faiss":
            self.vector_db = self._initialize_faiss(persist_directory)
        else:
            raise ValueError(f"Unsupported vector_db: {vector_db}")
    
    def _initialize_embeddings(self, model_type: str):
        """Initialize embedding model."""
        if model_type == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            return OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=api_key)
        
        elif model_type == "gemini":
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")
            return GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=api_key
            )
        
        elif model_type == "huggingface":
            # Use a free, local embedding model
            return HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        
        else:
            raise ValueError(f"Unsupported embedding model: {model_type}")
    
    def _initialize_chroma(self, persist_directory: str):
        """Initialize ChromaDB."""
        os.makedirs(persist_directory, exist_ok=True)
        client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        return client
    
    def _initialize_faiss(self, persist_directory: str):
        """Initialize FAISS (placeholder - implement if needed)."""
        # FAISS implementation would go here
        # For now, we'll use ChromaDB as default
        raise NotImplementedError("FAISS support coming soon. Please use ChromaDB.")
    
    def embed_documents(
        self,
        extracted_pdf: ExtractedPDF,
        collection_name: Optional[str] = None
    ) -> str:
        """
        Embed all chunks from extracted PDF and store in vector database.
        
        Args:
            extracted_pdf: ExtractedPDF object
            collection_name: Name for the collection (defaults to filename)
            
        Returns:
            Collection name/ID
        """
        if collection_name is None:
            collection_name = f"pdf_{os.path.splitext(extracted_pdf.filename)[0]}"
        
        # Get or create collection
        collection = self.vector_db.get_or_create_collection(
            name=collection_name,
            metadata={"source_file": extracted_pdf.filename}
        )
        
        # Prepare texts and metadata
        texts = [chunk.text for chunk in extracted_pdf.chunks]
        metadatas = []
        ids = []
        
        for chunk in extracted_pdf.chunks:
            metadatas.append({
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id,
                "source_file": extracted_pdf.filename,
                **chunk.metadata
            })
            ids.append(chunk.chunk_id)
        
        # Generate embeddings
        embeddings = self.embeddings.embed_documents(texts)
        
        # Add to collection
        collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        return collection_name
    
    def search(
        self,
        query: str,
        collection_name: str,
        k: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            collection_name: Name of collection to search
            k: Number of results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List of search results with documents, metadata, and distances
        """
        collection = self.vector_db.get_collection(name=collection_name)
        
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Search
        where = filter_dict if filter_dict else None
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where
        )
        
        # Format results
        formatted_results = []
        if results["documents"] and len(results["documents"][0]) > 0:
            for i in range(len(results["documents"][0])):
                formatted_results.append({
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i] if results["distances"] else None,
                    "id": results["ids"][0][i]
                })
        
        return formatted_results
    
    def get_collection_info(self, collection_name: str) -> Dict:
        """Get information about a collection."""
        collection = self.vector_db.get_collection(name=collection_name)
        count = collection.count()
        return {
            "name": collection_name,
            "count": count,
            "metadata": collection.metadata
        }
    
    def list_collections(self) -> List[str]:
        """List all collections."""
        collections = self.vector_db.list_collections()
        return [col.name for col in collections]

