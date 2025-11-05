"""
Question Answering Module
Implements RAG pipeline with citation tracking and confidence scoring.
"""

from typing import List, Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
try:
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
except ImportError:
    from langchain.schema import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
import os
import numpy as np
try:
    from .retriever import Retriever
except ImportError:
    from retriever import Retriever

load_dotenv()


class QAEngine:
    """Question answering engine with RAG and citation tracking."""
    
    def __init__(
        self,
        retriever: Retriever,
        llm_model: str = "openai",
        model_name: Optional[str] = None
    ):
        """
        Initialize QA engine.
        
        Args:
            retriever: Retriever instance
            llm_model: "openai", "gemini", or other supported models
            model_name: Specific model name (e.g., "gpt-4", "gpt-3.5-turbo")
        """
        self.retriever = retriever
        self.llm_model_type = llm_model
        self.llm = self._initialize_llm(llm_model, model_name)
    
    def _initialize_llm(self, model_type: str, model_name: Optional[str]):
        """Initialize LLM."""
        if model_type == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            
            if model_name is None:
                model_name = "gpt-3.5-turbo"
            
            return ChatOpenAI(
                model_name=model_name,
                openai_api_key=api_key,
                temperature=0.0
            )
        
        elif model_type == "gemini":
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")
            
            if model_name is None:
                model_name = "gemini-pro"
            
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=0.0
            )
        
        else:
            raise ValueError(f"Unsupported LLM model: {model_type}")
    
    def answer(
        self,
        question: str,
        collection_names: List[str],
        k: int = 5,
        include_figures: bool = True,
        return_sources: bool = True
    ) -> Dict:
        """
        Answer a question using RAG pipeline.
        
        Args:
            question: User question
            collection_names: List of collection names to search
            k: Number of documents to retrieve
            include_figures: Whether to include figures in answer
            return_sources: Whether to return source citations
            
        Returns:
            Dictionary with answer, sources, citations, and confidence score
        """
        # Retrieve relevant documents
        retrieved = self.retriever.retrieve(
            question,
            collection_names,
            k=k,
            include_figures=include_figures
        )
        
        # Build context
        context = self.retriever.get_source_context(retrieved)
        
        # Generate answer
        answer = self._generate_answer(question, context, retrieved)
        
        # Calculate citation integrity score
        integrity_score = self._calculate_integrity_score(question, answer, retrieved)
        
        # Format sources
        sources = []
        if return_sources:
            for doc in retrieved["documents"]:
                sources.append({
                    "text": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
                    "page": doc["metadata"].get("page_number", "N/A"),
                    "source_file": doc["source_file"],
                    "similarity": 1 - doc["distance"] if doc["distance"] is not None else 0.0
                })
        
        return {
            "answer": answer,
            "sources": sources,
            "figures": retrieved.get("figures", []),
            "citation_integrity_score": integrity_score,
            "avg_similarity": retrieved["avg_similarity"],
            "num_sources": len(retrieved["documents"])
        }
    
    def _generate_answer(self, question: str, context: str, retrieved: Dict) -> str:
        """Generate answer using LLM with retrieved context."""
        prompt_template = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a research assistant that answers questions based on provided source documents.
            Always base your answers on the provided context. If the context doesn't contain enough information,
            say so. Cite specific page numbers and sources when possible. Be concise and accurate."""),
            HumanMessage(content=f"""Context from research papers:
{context}

Question: {question}

Please provide a comprehensive answer based on the context above. Include specific citations (page numbers, source files) when referencing information.""")
        ])
        
        messages = prompt_template.format_messages()
        response = self.llm.invoke(messages)
        
        return response.content
    
    def _calculate_integrity_score(
        self,
        question: str,
        answer: str,
        retrieved: Dict
    ) -> float:
        """
        Calculate citation integrity score.
        
        This is a simplified version - ideally would compare embeddings
        of answer vs retrieved documents to ensure answer is grounded.
        """
        # Base score on average similarity of retrieved documents
        base_score = retrieved["avg_similarity"]
        
        # Check if answer mentions sources (page numbers, etc.)
        answer_lower = answer.lower()
        has_citations = any(
            "page" in answer_lower or
            "source" in answer_lower or
            "according to" in answer_lower
        )
        
        if has_citations:
            base_score += 0.1
        
        # Normalize to 0-1 range
        integrity_score = min(1.0, max(0.0, base_score))
        
        return integrity_score
    
    def generate_summary(
        self,
        collection_names: List[str],
        max_chunks: int = 20
    ) -> str:
        """
        Generate a semantic summary of the paper(s).
        
        Args:
            collection_names: List of collection names
            max_chunks: Maximum number of chunks to include
            
        Returns:
            Summary text
        """
        # Get all chunks from collections
        all_chunks = []
        for collection_name in collection_names:
            if collection_name in self.retriever.extracted_pdfs:
                pdf = self.retriever.extracted_pdfs[collection_name]
                all_chunks.extend(pdf.chunks[:max_chunks])
        
        # Combine text
        combined_text = "\n\n".join([chunk.text for chunk in all_chunks[:max_chunks]])
        
        prompt_template = ChatPromptTemplate.from_messages([
            SystemMessage(content="You are a research assistant that creates concise, informative summaries of academic papers."),
            HumanMessage(content=f"""Please create a comprehensive summary of this research paper:

{combined_text[:5000]}

Provide:
1. Main research question/objective
2. Methodology
3. Key findings
4. Conclusions
5. Significance""")
        ])
        
        messages = prompt_template.format_messages()
        response = self.llm.invoke(messages)
        
        return response.content

