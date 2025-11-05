# Setup Guide

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set Up Environment Variables**
   
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   GOOGLE_API_KEY=your_google_api_key_here
   ```
   
   **Getting API Keys:**
   - OpenAI: https://platform.openai.com/api-keys
   - Google (Gemini): https://makersuite.google.com/app/apikey

3. **Run the Application**
   
   **Web UI (Recommended):**
   ```bash
   streamlit run ui/app.py
   ```
   
   **Command Line:**
   ```bash
   python main.py --pdf path/to/paper.pdf --interactive
   ```

## Optional: Local LLaVA Setup

If you want to use LLaVA locally (requires GPU):

1. Install PyTorch with CUDA:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. LLaVA will be automatically downloaded on first use.

## Troubleshooting

### Import Errors
- Make sure you're in the project root directory
- Check that all dependencies are installed: `pip install -r requirements.txt`

### API Key Errors
- Verify your `.env` file exists in the root directory
- Check that API keys are valid and have proper permissions
- For OpenAI: Ensure you have access to GPT-4 Vision if using that model
- For Gemini: Ensure API is enabled in Google Cloud Console

### Memory Issues
- Reduce chunk size in extractor
- Process PDFs one at a time
- Use smaller embedding models (e.g., HuggingFace local models)

### ChromaDB Issues
- Delete `data/vector_db` folder if you encounter corruption
- Check disk space availability

