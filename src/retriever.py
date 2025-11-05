"""
Retriever Module
Handles retrieval of relevant documents and figures for RAG pipeline.
"""

from typing import List, Dict, Optional
try:
    from .embedder import Embedder
    from .vision_model import VisionModel
    from .extractor import ExtractedPDF, PDFFigure
except ImportError:
    from embedder import Embedder
    from vision_model import VisionModel
    from extractor import ExtractedPDF, PDFFigure
import numpy as np


class Retriever:
    """Retrieves relevant documents and figures for queries."""
    
    def __init__(self, embedder: Embedder, vision_model: Optional[VisionModel] = None):
        """
        Initialize retriever.
        
        Args:
            embedder: Embedder instance for vector search
            vision_model: Optional VisionModel instance for figure understanding
        """
        self.embedder = embedder
        self.vision_model = vision_model
        self.extracted_pdfs: Dict[str, ExtractedPDF] = {}
    
    def register_pdf(self, extracted_pdf: ExtractedPDF, collection_name: Optional[str] = None):
        """Register an extracted PDF for retrieval."""
        if collection_name is None:
            collection_name = f"pdf_{extracted_pdf.filename}"
        
        self.extracted_pdfs[collection_name] = extracted_pdf
    
    def retrieve(
        self,
        query: str,
        collection_names: List[str],
        k: int = 5,
        include_figures: bool = True,
        figure_threshold: float = 0.7
    ) -> Dict:
        """
        Retrieve relevant documents and figures for a query.
        
        Args:
            query: Search query
            collection_names: List of collection names to search
            k: Number of text chunks to retrieve
            include_figures: Whether to include relevant figures
            figure_threshold: Similarity threshold for including figures
            
        Returns:
            Dictionary with retrieved documents, figures, and metadata
        """
        retrieved_docs = []
        retrieved_figures = []
        
        # Search across all collections
        for collection_name in collection_names:
            if collection_name not in self.extracted_pdfs:
                continue
            
            # Retrieve text chunks
            results = self.embedder.search(query, collection_name, k=k)
            
            for result in results:
                retrieved_docs.append({
                    "text": result["document"],
                    "metadata": result["metadata"],
                    "distance": result["distance"],
                    "collection": collection_name,
                    "source_file": self.extracted_pdfs[collection_name].filename
                })
            
            # Retrieve relevant figures if requested
            if include_figures and self.vision_model:
                extracted_pdf = self.extracted_pdfs[collection_name]
                figures = self._retrieve_relevant_figures(
                    query, extracted_pdf, threshold=figure_threshold
                )
                retrieved_figures.extend(figures)
        
        # Sort by distance (lower is better)
        retrieved_docs.sort(key=lambda x: x["distance"] if x["distance"] is not None else float('inf'))
        
        # Calculate average similarity (1 - distance for cosine similarity)
        avg_similarity = 1 - np.mean([d["distance"] for d in retrieved_docs if d["distance"] is not None])
        
        return {
            "documents": retrieved_docs[:k],
            "figures": retrieved_figures,
            "query": query,
            "avg_similarity": float(avg_similarity),
            "num_results": len(retrieved_docs)
        }
    
    def _retrieve_relevant_figures(
        self,
        query: str,
        extracted_pdf: ExtractedPDF,
        threshold: float = 0.7
    ) -> List[Dict]:
        """Retrieve figures relevant to the query."""
        relevant_figures = []
        
        # For each figure, check if its description matches the query
        # This is a simple keyword-based approach - could be enhanced with embeddings
        query_lower = query.lower()
        
        for figure in extracted_pdf.figures:
            if figure.description:
                description_lower = figure.description.lower()
                # Simple relevance check - could be improved with semantic similarity
                if any(term in description_lower for term in query_lower.split() if len(term) > 3):
                    relevant_figures.append({
                        "figure": figure,
                        "relevance_score": 0.8,  # Placeholder
                        "description": figure.description,
                        "source_file": extracted_pdf.filename
                    })
        
        return relevant_figures
    
    def get_source_context(self, retrieved_results: Dict, max_chars: int = 2000) -> str:
        """
        Build source context from retrieved results.
        
        Args:
            retrieved_results: Results from retrieve() method
            max_chars: Maximum characters for context
            
        Returns:
            Formatted source context string
        """
        context_parts = []
        
        for doc in retrieved_results["documents"]:
            context_parts.append(
                f"[Source: {doc['source_file']}, Page {doc['metadata'].get('page_number', 'N/A')}]\n"
                f"{doc['text']}\n"
            )
        
        context = "\n".join(context_parts)
        
        # Truncate if too long
        if len(context) > max_chars:
            context = context[:max_chars] + "..."
        
        return context

