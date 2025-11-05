"""
Streamlit UI for Multimodal Research Assistant
"""

import streamlit as st
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from extractor import PDFExtractor
from embedder import Embedder
from vision_model import VisionModel
from retriever import Retriever
from qa import QAEngine

# Page configuration
st.set_page_config(
    page_title="Multimodal Research Assistant",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "extracted_pdfs" not in st.session_state:
    st.session_state.extracted_pdfs = {}
if "collections" not in st.session_state:
    st.session_state.collections = []
if "qa_engine" not in st.session_state:
    st.session_state.qa_engine = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None


def initialize_components():
    """Initialize QA components."""
    if st.session_state.qa_engine is None:
        with st.spinner("Initializing components..."):
            # Initialize components
            embedding_model = st.sidebar.selectbox(
                "Embedding Model",
                ["openai", "gemini", "huggingface"],
                index=0
            )
            
            llm_model = st.sidebar.selectbox(
                "LLM Model",
                ["openai", "gemini"],
                index=0
            )
            
            vision_model_type = st.sidebar.selectbox(
                "Vision Model",
                ["gemini", "openai"],
                index=0
            )
            
            try:
                embedder = Embedder(embedding_model=embedding_model)
                vision_model = VisionModel(model_type=vision_model_type)
                retriever = Retriever(embedder, vision_model)
                qa_engine = QAEngine(retriever, llm_model=llm_model)
                
                st.session_state.embedder = embedder
                st.session_state.vision_model = vision_model
                st.session_state.retriever = retriever
                st.session_state.qa_engine = qa_engine
                
                st.success("Components initialized successfully!")
            except Exception as e:
                st.error(f"Error initializing components: {str(e)}")
                st.info("Make sure you have set your API keys in a .env file")


def main():
    """Main application."""
    st.title("📚 Multimodal Research Assistant")
    st.markdown("Upload PDFs, extract content, and ask questions with AI-powered understanding")
    
    # Sidebar
    st.sidebar.title("Settings")
    
    # Initialize components
    initialize_components()
    
    if st.session_state.qa_engine is None:
        st.warning("Please initialize components in the sidebar first.")
        return
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Upload PDFs", "🔍 Ask Questions", "📊 View Figures", "📝 Summary"])
    
    # Tab 1: Upload PDFs
    with tab1:
        st.header("Upload and Process PDFs")
        
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                if uploaded_file.name not in st.session_state.extracted_pdfs:
                    st.write(f"Processing: {uploaded_file.name}")
                    
                    # Save uploaded file temporarily
                    temp_path = f"data/temp_{uploaded_file.name}"
                    os.makedirs("data", exist_ok=True)
                    
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Extract PDF
                    with st.spinner(f"Extracting content from {uploaded_file.name}..."):
                        extractor = PDFExtractor()
                        extracted = extractor.extract(temp_path)
                        
                        # Process figures with vision model
                        if extracted.figures:
                            st.write(f"Processing {len(extracted.figures)} figures...")
                            extracted.figures = st.session_state.vision_model.describe_figures(
                                extracted.figures,
                                context=f"Research paper: {extracted.metadata.get('title', uploaded_file.name)}"
                            )
                        
                        # Embed and store
                        with st.spinner("Creating embeddings..."):
                            collection_name = st.session_state.embedder.embed_documents(extracted)
                            st.session_state.retriever.register_pdf(extracted, collection_name)
                            st.session_state.collections.append(collection_name)
                            st.session_state.extracted_pdfs[uploaded_file.name] = extracted
                        
                        # Clean up temp file
                        os.remove(temp_path)
                        
                        st.success(f"✅ {uploaded_file.name} processed successfully!")
                        st.json({
                            "Pages": extracted.metadata.get("page_count", 0),
                            "Chunks": len(extracted.chunks),
                            "Figures": len(extracted.figures),
                            "Collection": collection_name
                        })
        
        # Display processed PDFs
        if st.session_state.extracted_pdfs:
            st.subheader("Processed PDFs")
            for filename, extracted in st.session_state.extracted_pdfs.items():
                with st.expander(f"📄 {filename}"):
                    st.write(f"**Title:** {extracted.metadata.get('title', 'N/A')}")
                    st.write(f"**Author:** {extracted.metadata.get('author', 'N/A')}")
                    st.write(f"**Pages:** {extracted.metadata.get('page_count', 0)}")
                    st.write(f"**Chunks:** {len(extracted.chunks)}")
                    st.write(f"**Figures:** {len(extracted.figures)}")
    
    # Tab 2: Ask Questions
    with tab2:
        st.header("Ask Questions")
        
        if not st.session_state.collections:
            st.warning("Please upload and process at least one PDF first.")
        else:
            # Question input
            question = st.text_area(
                "Enter your question:",
                height=100,
                placeholder="e.g., What is the main methodology used in this paper?"
            )
            
            col1, col2 = st.columns([1, 4])
            with col1:
                k = st.number_input("Number of sources", min_value=1, max_value=10, value=5)
            with col2:
                include_figures = st.checkbox("Include relevant figures", value=True)
            
            if st.button("🔍 Search & Answer", type="primary"):
                if question:
                    with st.spinner("Searching and generating answer..."):
                        result = st.session_state.qa_engine.answer(
                            question,
                            st.session_state.collections,
                            k=k,
                            include_figures=include_figures
                        )
                        
                        # Display answer
                        st.subheader("Answer")
                        st.write(result["answer"])
                        
                        # Citation integrity score
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric(
                                "Citation Integrity",
                                f"{result['citation_integrity_score']:.2%}"
                            )
                        with col2:
                            st.metric(
                                "Avg Similarity",
                                f"{result['avg_similarity']:.2%}"
                            )
                        with col3:
                            st.metric("Sources", result["num_sources"])
                        
                        # Sources
                        with st.expander("📚 View Sources"):
                            for i, source in enumerate(result["sources"], 1):
                                st.write(f"**Source {i}** (Page {source['page']}, Similarity: {source['similarity']:.2%})")
                                st.write(f"*File:* {source['source_file']}")
                                st.write(f"*Excerpt:* {source['text']}")
                                st.divider()
                        
                        # Figures
                        if result.get("figures"):
                            st.subheader("Relevant Figures")
                            for fig_info in result["figures"]:
                                figure = fig_info["figure"]
                                with st.expander(f"Figure from {fig_info['source_file']} (Page {figure.page_number})"):
                                    st.image(figure.image_path, caption=figure.description)
                else:
                    st.warning("Please enter a question.")
    
    # Tab 3: View Figures
    with tab3:
        st.header("Extracted Figures")
        
        if not st.session_state.extracted_pdfs:
            st.warning("No PDFs processed yet.")
        else:
            selected_pdf = st.selectbox(
                "Select PDF",
                list(st.session_state.extracted_pdfs.keys())
            )
            
            if selected_pdf:
                extracted = st.session_state.extracted_pdfs[selected_pdf]
                
                if extracted.figures:
                    st.write(f"Found {len(extracted.figures)} figures")
                    
                    for i, figure in enumerate(extracted.figures):
                        with st.expander(f"Figure {i+1} (Page {figure.page_number})"):
                            st.image(figure.image_path)
                            if figure.description:
                                st.write("**Description:**")
                                st.write(figure.description)
                            if figure.caption:
                                st.write(f"**Caption:** {figure.caption}")
                else:
                    st.info("No figures found in this PDF.")
    
    # Tab 4: Summary
    with tab4:
        st.header("Paper Summary")
        
        if not st.session_state.collections:
            st.warning("Please upload and process at least one PDF first.")
        else:
            if st.button("Generate Summary", type="primary"):
                with st.spinner("Generating summary..."):
                    summary = st.session_state.qa_engine.generate_summary(
                        st.session_state.collections
                    )
                    st.write(summary)


if __name__ == "__main__":
    main()

