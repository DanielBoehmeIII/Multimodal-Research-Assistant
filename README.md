# Multimodal Research Assistant

An AI-powered research assistant that can read, understand, and query academic PDFs with both text and figures. It extracts content, interprets charts using vision-language models, stores embeddings for retrieval, and answers questions grounded in source material with citations.

## Features

- **PDF Extraction**: Extract full text, metadata, tables, and figures from PDFs using PyMuPDF
- **Vision Understanding**: Use multimodal models (Gemini, OpenAI GPT-4 Vision) to describe and interpret figures
- **Embedding & Storage**: Generate embeddings using OpenAI or Gemini and store in ChromaDB
- **RAG Pipeline**: Implement retrieval-augmented generation with LangChain
- **Citation Tracking**: Source citation tracing and confidence scoring
- **Citation Integrity Score**: Cosine similarity between answer and retrieved documents
- **Web UI**: Clean, minimal Streamlit interface with file upload, query input, and source view
- **Auto-summarization**: Generate semantic summaries of entire papers
- **Interactive Figures**: Display figure thumbnails with AI-generated captions

## Architecture

```
┌─────────────┐
│   PDF File  │
└──────┬──────┘
       │
       ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Extractor  │────▶│  Vision Model│────▶│  Embedder   │
│  (PyMuPDF)  │     │  (Gemini/    │     │  (OpenAI/   │
│             │     │   GPT-4V)    │     │   Gemini)   │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                  │
                                                  ▼
                                          ┌─────────────┐
                                          │  ChromaDB   │
                                          │  (Vector DB)│
                                          └──────┬──────┘
                                                 │
                                                 ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Retriever │────▶│  QA Engine  │────▶│  Streamlit  │
│             │     │  (LangChain)│     │     UI      │
└─────────────┘     └─────────────┘     └─────────────┘
```

## Installation

### Prerequisites

- Python 3.8+
- pip or conda

### Setup

1. Clone the repository:
```bash
cd "Multimodal Research Assistant"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_openai_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

## Usage

### Web UI (Recommended)

1. Start the Streamlit app:
```bash
streamlit run ui/app.py
```

2. Open your browser to the URL shown (typically `http://localhost:8501`)

3. Upload PDFs in the "Upload PDFs" tab
4. Ask questions in the "Ask Questions" tab
5. View extracted figures in the "View Figures" tab
6. Generate summaries in the "Summary" tab

### Command Line Interface

Process a PDF:
```bash
python main.py --pdf path/to/paper.pdf
```

Ask a question:
```bash
python main.py --query "What is the main methodology?" --collection pdf_paper_name
```

Generate a summary:
```bash
python main.py --summary --collection pdf_paper_name
```

Interactive Q&A:
```bash
python main.py --pdf path/to/paper.pdf --interactive
```

### Python API

```python
from src.extractor import PDFExtractor
from src.embedder import Embedder
from src.vision_model import VisionModel
from src.retriever import Retriever
from src.qa import QAEngine

# Extract PDF
extractor = PDFExtractor()
extracted = extractor.extract("paper.pdf")

# Process figures
vision_model = VisionModel(model_type="gemini")
extracted.figures = vision_model.describe_figures(extracted.figures)

# Embed and store
embedder = Embedder(embedding_model="openai")
collection_name = embedder.embed_documents(extracted)

# Setup QA
retriever = Retriever(embedder, vision_model)
retriever.register_pdf(extracted, collection_name)
qa_engine = QAEngine(retriever, llm_model="openai")

# Ask questions
result = qa_engine.answer("What is the main finding?", [collection_name])
print(result["answer"])
print(f"Citation Integrity: {result['citation_integrity_score']:.2%}")
```

## Project Structure

```
Multimodal Research Assistant/
├── src/
│   ├── __init__.py
│   ├── extractor.py      # PDF extraction (text, figures, tables)
│   ├── embedder.py       # Embedding generation and vector storage
│   ├── vision_model.py   # Vision model integration for figures
│   ├── retriever.py      # Document retrieval for RAG
│   └── qa.py             # Question answering with citations
├── ui/
│   └── app.py            # Streamlit web interface
├── main.py               # CLI entry point
├── requirements.txt      # Python dependencies
├── README.md            # This file
└── .env                 # Environment variables (create this)
```

## Configuration

### Embedding Models

- **OpenAI**: `text-embedding-3-small` (default, requires API key)
- **Gemini**: `models/embedding-001` (requires Google API key)
- **HuggingFace**: `sentence-transformers/all-MiniLM-L6-v2` (local, free)

### LLM Models

- **OpenAI**: `gpt-3.5-turbo` or `gpt-4` (default)
- **Gemini**: `gemini-pro` (requires Google API key)

### Vision Models

- **Gemini**: `gemini-pro-vision` (default, requires Google API key)
- **OpenAI**: `gpt-4-vision-preview` (requires OpenAI API key)
- **LLaVA**: Local model (requires GPU, see setup instructions)

### Vector Database

- **ChromaDB**: Persistent local storage (default)
- **FAISS**: Coming soon

## Citation Integrity Score

The citation integrity score measures how well the generated answer is grounded in the retrieved source documents. It's calculated as:

1. **Base Score**: Average cosine similarity between query and retrieved documents
2. **Citation Bonus**: +0.1 if answer mentions sources (page numbers, etc.)
3. **Normalization**: Score is clamped to [0, 1] range

Higher scores indicate better grounding in source material.

## Limitations

- Table extraction is basic (PyMuPDF has limited table support). For production, consider using `pdfplumber` or `camelot`.
- Figure retrieval uses simple keyword matching. Could be enhanced with semantic similarity.
- Citation integrity score is simplified. Full implementation would compare answer embeddings vs source embeddings.

## Future Enhancements

- [ ] Enhanced table extraction with pdfplumber/camelot
- [ ] Semantic figure retrieval using embeddings
- [ ] Multi-document cross-referencing
- [ ] Export answers to LaTeX/Word with proper citations
- [ ] Support for more vision models (LLaVA local setup)
- [ ] Batch processing of multiple PDFs
- [ ] PDF annotation and highlighting

## Troubleshooting

### API Key Errors
Make sure your `.env` file is in the root directory and contains valid API keys.

### Import Errors
Ensure all dependencies are installed: `pip install -r requirements.txt`

### Memory Issues
For large PDFs, consider:
- Reducing chunk size
- Processing figures separately
- Using smaller embedding models

### Vision Model Issues
- Gemini: Requires valid Google API key
- OpenAI: Requires GPT-4 Vision access
- LLaVA: Requires GPU and proper setup

## License

This project is provided as-is for research and educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- PyMuPDF for PDF processing
- LangChain for RAG pipeline
- ChromaDB for vector storage
- OpenAI and Google for API access

