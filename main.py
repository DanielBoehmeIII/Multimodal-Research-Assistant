"""
Main entry point for Multimodal Research Assistant
Can be run as a CLI tool or imported as a library
"""

import argparse
import os
from pathlib import Path
from src.extractor import PDFExtractor
from src.embedder import Embedder
from src.vision_model import VisionModel
from src.retriever import Retriever
from src.qa import QAEngine


def process_pdf(pdf_path: str, output_dir: str = "data/extracted"):
    """Process a single PDF file."""
    print(f"Processing PDF: {pdf_path}")
    
    # Extract
    extractor = PDFExtractor(output_dir=output_dir)
    extracted = extractor.extract(pdf_path)
    
    print(f"Extracted {len(extracted.chunks)} chunks and {len(extracted.figures)} figures")
    
    # Process figures
    vision_model = VisionModel(model_type="gemini")
    extracted.figures = vision_model.describe_figures(extracted.figures)
    
    # Embed
    embedder = Embedder(embedding_model="openai")
    collection_name = embedder.embed_documents(extracted)
    
    print(f"Embedded and stored in collection: {collection_name}")
    
    return extracted, collection_name


def interactive_qa(collection_names: list):
    """Interactive Q&A session."""
    embedder = Embedder(embedding_model="openai")
    vision_model = VisionModel(model_type="gemini")
    retriever = Retriever(embedder, vision_model)
    qa_engine = QAEngine(retriever, llm_model="openai")
    
    print("\n=== Interactive Q&A ===")
    print("Type 'quit' to exit\n")
    
    while True:
        question = input("Question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        result = qa_engine.answer(question, collection_names)
        
        print("\nAnswer:")
        print(result["answer"])
        print(f"\nCitation Integrity Score: {result['citation_integrity_score']:.2%}")
        print(f"Sources: {result['num_sources']}")
        print("\n" + "="*50 + "\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Multimodal Research Assistant")
    parser.add_argument("--pdf", type=str, help="Path to PDF file to process")
    parser.add_argument("--query", type=str, help="Question to ask")
    parser.add_argument("--collection", type=str, help="Collection name to query")
    parser.add_argument("--summary", action="store_true", help="Generate summary")
    parser.add_argument("--interactive", action="store_true", help="Start interactive Q&A")
    
    args = parser.parse_args()
    
    if args.pdf:
        extracted, collection_name = process_pdf(args.pdf)
        print(f"\nProcessed PDF. Collection: {collection_name}")
        
        if args.interactive:
            interactive_qa([collection_name])
    
    elif args.query and args.collection:
        embedder = Embedder(embedding_model="openai")
        vision_model = VisionModel(model_type="gemini")
        retriever = Retriever(embedder, vision_model)
        qa_engine = QAEngine(retriever, llm_model="openai")
        
        result = qa_engine.answer(args.query, [args.collection])
        print("\nAnswer:")
        print(result["answer"])
        print(f"\nCitation Integrity: {result['citation_integrity_score']:.2%}")
    
    elif args.summary and args.collection:
        embedder = Embedder(embedding_model="openai")
        vision_model = VisionModel(model_type="gemini")
        retriever = Retriever(embedder, vision_model)
        qa_engine = QAEngine(retriever, llm_model="openai")
        
        summary = qa_engine.generate_summary([args.collection])
        print("\nSummary:")
        print(summary)
    
    else:
        print("Use --help for usage information")
        print("\nOr run with Streamlit:")
        print("  streamlit run ui/app.py")


if __name__ == "__main__":
    main()

