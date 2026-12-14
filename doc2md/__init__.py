"""doc2md: PDF / DOCX / PPTX -> Markdown, diagrams as shape-faithful Mermaid.

Agentic pipeline on Hugging Face models (default Qwen/Qwen2.5-VL-7B-Instruct).
"""
from .pipeline import convert, load_config

__all__ = ["convert", "load_config"]
__version__ = "0.1.0"
