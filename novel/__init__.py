"""
PhishGuard AI - Novel Components
================================
Unique AI components for phishing detection:
- PhishingDNAEncoder: URL-to-DNA encoding (patent-worthy)
- URLBert: Custom transformer pre-trained on URLs
- PhishRAG: Multi-modal RAG for threat intelligence
- ThreatEvolutionEngine: Pattern mutation tracking
- DNAExplainer: Explainable AI for phishing detection

NEW ADDITIONS:
- PhishLLM: Custom language model built from scratch
- DNAEmbeddings: Novel URL embedding model
- PhishRAGv2: Completely new RAG architecture
"""

from .dna_encoder import PhishingDNAEncoder
from .url_bert import URLBert, URLBertConfig
from .phish_rag import PhishRAG
from .evolution_engine import ThreatEvolutionEngine
from .explainer import DNAExplainer

# NEW: Custom LLM and RAG
from .phish_llm import PhishLLM, PhishLLMConfig, ThreatTokenizer, create_phish_llm_small, create_phish_llm_base
from .dna_embeddings import DNAEmbedding, DNAEmbeddingConfig, create_dna_embedding_small, create_dna_embedding_base
from .phish_rag_v2 import PhishRAGv2, create_phish_rag_v2

__all__ = [
    # Original
    "PhishingDNAEncoder",
    "URLBert",
    "URLBertConfig",
    "PhishRAG",
    "ThreatEvolutionEngine",
    "DNAExplainer",
    
    # NEW: Custom LLM
    "PhishLLM",
    "PhishLLMConfig",
    "ThreatTokenizer",
    "create_phish_llm_small",
    "create_phish_llm_base",
    
    # NEW: DNA Embeddings
    "DNAEmbedding",
    "DNAEmbeddingConfig",
    "create_dna_embedding_small",
    "create_dna_embedding_base",
    
    # NEW: PhishRAG v2
    "PhishRAGv2",
    "create_phish_rag_v2",
]
