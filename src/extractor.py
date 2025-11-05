"""
PDF Extractor Module
Extracts text, metadata, tables, and figures from PDF files using PyMuPDF.
"""

import fitz  # PyMuPDF
import os
from typing import List, Dict, Optional, Tuple
from PIL import Image
import io
import json
from dataclasses import dataclass, asdict


@dataclass
class PDFChunk:
    """Represents a chunk of extracted PDF content."""
    text: str
    page_number: int
    chunk_id: str
    metadata: Dict


@dataclass
class PDFFigure:
    """Represents an extracted figure from PDF."""
    image_path: str
    page_number: int
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    figure_id: str
    caption: Optional[str] = None
    description: Optional[str] = None


@dataclass
class ExtractedPDF:
    """Complete extracted PDF data structure."""
    filename: str
    full_text: str
    metadata: Dict
    chunks: List[PDFChunk]
    figures: List[PDFFigure]
    tables: List[Dict]


class PDFExtractor:
    """Extracts content from PDF files."""
    
    def __init__(self, output_dir: str = "data/extracted"):
        """
        Initialize PDF extractor.
        
        Args:
            output_dir: Directory to save extracted figures and metadata
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)
    
    def extract(self, pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> ExtractedPDF:
        """
        Extract all content from a PDF file.
        
        Args:
            pdf_path: Path to PDF file
            chunk_size: Size of text chunks for embedding
            chunk_overlap: Overlap between chunks
            
        Returns:
            ExtractedPDF object with all extracted content
        """
        doc = fitz.open(pdf_path)
        filename = os.path.basename(pdf_path)
        
        # Extract metadata
        metadata = self._extract_metadata(doc)
        
        # Extract full text
        full_text = self._extract_text(doc)
        
        # Extract chunks
        chunks = self._extract_chunks(doc, chunk_size, chunk_overlap)
        
        # Extract figures
        figures = self._extract_figures(doc, filename)
        
        # Extract tables (basic extraction)
        tables = self._extract_tables(doc)
        
        doc.close()
        
        return ExtractedPDF(
            filename=filename,
            full_text=full_text,
            metadata=metadata,
            chunks=chunks,
            figures=figures,
            tables=tables
        )
    
    def _extract_metadata(self, doc: fitz.Document) -> Dict:
        """Extract PDF metadata."""
        metadata = doc.metadata
        return {
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
            "subject": metadata.get("subject", ""),
            "creator": metadata.get("creator", ""),
            "producer": metadata.get("producer", ""),
            "creation_date": metadata.get("creationDate", ""),
            "modification_date": metadata.get("modDate", ""),
            "page_count": len(doc),
            "total_chars": sum(len(page.get_text()) for page in doc)
        }
    
    def _extract_text(self, doc: fitz.Document) -> str:
        """Extract full text from PDF."""
        text_parts = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            text_parts.append(f"--- Page {page_num + 1} ---\n{text}\n")
        return "\n".join(text_parts)
    
    def _extract_chunks(self, doc: fitz.Document, chunk_size: int, chunk_overlap: int) -> List[PDFChunk]:
        """Extract text chunks for embedding."""
        chunks = []
        chunk_id = 0
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            # Simple chunking by character count with overlap
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end]
                
                if chunk_text.strip():
                    chunks.append(PDFChunk(
                        text=chunk_text,
                        page_number=page_num + 1,
                        chunk_id=f"chunk_{chunk_id}",
                        metadata={
                            "source_page": page_num + 1,
                            "chunk_index": chunk_id,
                            "char_start": start,
                            "char_end": min(end, len(text))
                        }
                    ))
                    chunk_id += 1
                
                start = end - chunk_overlap
                if start >= len(text):
                    break
        
        return chunks
    
    def _extract_figures(self, doc: fitz.Document, filename: str) -> List[PDFFigure]:
        """Extract figures/images from PDF."""
        figures = []
        figure_id = 0
        base_name = os.path.splitext(filename)[0]
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)
            
            for img_index, img in enumerate(image_list):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    # Save figure
                    figure_filename = f"{base_name}_page{page_num+1}_fig{figure_id}.{image_ext}"
                    figure_path = os.path.join(self.output_dir, "figures", figure_filename)
                    
                    with open(figure_path, "wb") as img_file:
                        img_file.write(image_bytes)
                    
                    # Get image bounding box if available
                    image_rects = page.get_image_rects(xref)
                    bbox = (0, 0, 0, 0)
                    if image_rects:
                        rect = image_rects[0]
                        bbox = (rect.x0, rect.y0, rect.x1, rect.y1)
                    
                    figures.append(PDFFigure(
                        image_path=figure_path,
                        page_number=page_num + 1,
                        bbox=bbox,
                        figure_id=f"fig_{figure_id}"
                    ))
                    
                    figure_id += 1
                except Exception as e:
                    print(f"Error extracting figure {img_index} from page {page_num + 1}: {e}")
                    continue
        
        return figures
    
    def _extract_tables(self, doc: fitz.Document) -> List[Dict]:
        """Extract tables from PDF (basic implementation)."""
        tables = []
        # Note: PyMuPDF has limited table extraction. For production, 
        # consider using pdfplumber or camelot for better table extraction
        for page_num in range(len(doc)):
            page = doc[page_num]
            # Basic table detection - look for tabular patterns in text
            text = page.get_text()
            # This is a placeholder - implement proper table extraction if needed
            # For now, return empty list
        return tables
    
    def save_extraction(self, extracted: ExtractedPDF, output_path: str):
        """Save extracted PDF data to JSON file."""
        data = {
            "filename": extracted.filename,
            "metadata": extracted.metadata,
            "full_text": extracted.full_text,
            "chunks": [asdict(chunk) for chunk in extracted.chunks],
            "figures": [
                {
                    "image_path": fig.image_path,
                    "page_number": fig.page_number,
                    "bbox": fig.bbox,
                    "figure_id": fig.figure_id,
                    "caption": fig.caption,
                    "description": fig.description
                }
                for fig in extracted.figures
            ],
            "tables": extracted.tables
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

