"""
Vision Model Module
Uses multimodal models to understand and describe figures extracted from PDFs.
"""

import os
import io
from typing import List, Optional
from PIL import Image
import base64
from dotenv import load_dotenv
try:
    from .extractor import PDFFigure
except ImportError:
    from extractor import PDFFigure

load_dotenv()


class VisionModel:
    """Handles vision model integration for figure understanding."""
    
    def __init__(self, model_type: str = "gemini"):
        """
        Initialize vision model.
        
        Args:
            model_type: "gemini", "llava", or "openai" (Claude requires API)
        """
        self.model_type = model_type
        self.model = self._initialize_model(model_type)
    
    def _initialize_model(self, model_type: str):
        """Initialize the vision model."""
        if model_type == "gemini":
            try:
                import google.generativeai as genai
                api_key = os.getenv("GOOGLE_API_KEY")
                if not api_key:
                    raise ValueError("GOOGLE_API_KEY not found in environment variables")
                genai.configure(api_key=api_key)
                return genai.GenerativeModel('gemini-pro-vision')
            except ImportError:
                raise ImportError("google-generativeai not installed. Run: pip install google-generativeai")
        
        elif model_type == "llava":
            # LLaVA implementation would require transformers and torch
            # This is a placeholder for local LLaVA setup
            try:
                from transformers import LlavaProcessor, LlavaForConditionalGeneration
                import torch
                
                model_id = "llava-hf/llava-1.5-7b-hf"
                processor = LlavaProcessor.from_pretrained(model_id)
                model = LlavaForConditionalGeneration.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    low_cpu_mem_usage=True
                )
                return {"processor": processor, "model": model}
            except ImportError:
                raise ImportError("LLaVA requires transformers and torch. Install with: pip install transformers torch")
        
        elif model_type == "openai":
            try:
                from openai import OpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not found in environment variables")
                return OpenAI(api_key=api_key)
            except ImportError:
                raise ImportError("openai package not installed")
        
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def describe_figure(
        self,
        figure_path: str,
        prompt: Optional[str] = None,
        context: Optional[str] = None
    ) -> str:
        """
        Generate a description of a figure.
        
        Args:
            figure_path: Path to figure image
            prompt: Optional custom prompt
            context: Optional context about the paper/figure
            
        Returns:
            Description of the figure
        """
        if not os.path.exists(figure_path):
            return f"Error: Figure not found at {figure_path}"
        
        image = Image.open(figure_path)
        
        if self.model_type == "gemini":
            return self._describe_with_gemini(image, prompt, context)
        elif self.model_type == "llava":
            return self._describe_with_llava(image, prompt, context)
        elif self.model_type == "openai":
            return self._describe_with_openai(image, prompt, context)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def _describe_with_gemini(self, image: Image.Image, prompt: Optional[str], context: Optional[str]) -> str:
        """Describe figure using Gemini."""
        if prompt is None:
            prompt = """Analyze this figure from a research paper. Provide:
1. A detailed description of what the figure shows
2. The type of visualization (chart, diagram, table, etc.)
3. Key data points, trends, or patterns visible
4. Any text, labels, or annotations in the figure
5. Potential significance or interpretation"""
        
        if context:
            prompt = f"Context: {context}\n\n{prompt}"
        
        try:
            response = self.model.generate_content([image, prompt])
            return response.text
        except Exception as e:
            return f"Error generating description: {str(e)}"
    
    def _describe_with_llava(self, image: Image.Image, prompt: Optional[str], context: Optional[str]) -> str:
        """Describe figure using LLaVA."""
        if prompt is None:
            prompt = "Describe this figure in detail. What does it show? What are the key elements, data points, and patterns?"
        
        if context:
            prompt = f"{context}\n\n{prompt}"
        
        try:
            processor = self.model["processor"]
            model = self.model["model"]
            
            inputs = processor(images=image, text=prompt, return_tensors="pt")
            outputs = model.generate(**inputs, max_new_tokens=200)
            response = processor.decode(outputs[0], skip_special_tokens=True)
            return response
        except Exception as e:
            return f"Error generating description: {str(e)}"
    
    def _describe_with_openai(self, image: Image.Image, prompt: Optional[str], context: Optional[str]) -> str:
        """Describe figure using OpenAI GPT-4 Vision."""
        if prompt is None:
            prompt = """Analyze this figure from a research paper. Provide:
1. A detailed description of what the figure shows
2. The type of visualization
3. Key data points, trends, or patterns
4. Any text, labels, or annotations
5. Potential significance or interpretation"""
        
        if context:
            prompt = f"Context: {context}\n\n{prompt}"
        
        try:
            import base64
            
            # Convert image to base64
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            image_base64 = base64.b64encode(buffered.getvalue()).decode()
            
            response = self.model.chat.completions.create(
                model="gpt-4-vision-preview",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating description: {str(e)}"
    
    def describe_figures(self, figures: List[PDFFigure], context: Optional[str] = None) -> List[PDFFigure]:
        """
        Describe multiple figures.
        
        Args:
            figures: List of PDFFigure objects
            context: Optional context about the paper
            
        Returns:
            List of PDFFigure objects with descriptions populated
        """
        for figure in figures:
            if figure.description is None:
                figure.description = self.describe_figure(
                    figure.image_path,
                    context=context
                )
        return figures
    
    def generate_caption(self, figure_path: str) -> str:
        """Generate a short caption for a figure."""
        prompt = "Generate a concise, informative caption (1-2 sentences) for this figure."
        return self.describe_figure(figure_path, prompt=prompt)

