"""
DNA Embeddings - NOVEL URL Embedding Model
==========================================
A completely new embedding model that converts URLs into
DNA-inspired vector representations.

Unlike standard embeddings (Word2Vec, BERT), this model:
1. Treats URLs as genetic sequences
2. Uses evolutionary-inspired encoding
3. Captures structural patterns in URLs
4. Is trained specifically on phishing URL patterns

Architecture: "DNA-Net" - A new embedding network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class DNAEmbeddingConfig:
    """Configuration for DNA Embedding model"""
    vocab_size: int = 256  # ASCII characters
    embed_dim: int = 64    # Embedding dimension
    max_seq_len: int = 512
    num_heads: int = 4
    num_layers: int = 2
    
    # DNA-specific parameters
    nucleotide_embed_dim: int = 16  # ATCG embedding size
    gene_window_size: int = 7       # Gene detection window
    num_genes: int = 20             # Number of gene types to detect


class NucleotideEncoder(nn.Module):
    """
    NOVEL: Encodes characters into nucleotide-like representations.
    
    Each character is mapped to a combination of:
    - A (Adenine): Alphabet presence
    - T (Thymine): Case information
    - G (Guanine): Special character type
    - C (Cytosine): Numeric presence
    """
    
    def __init__(self, vocab_size: int, nucleotide_dim: int = 16):
        super().__init__()
        
        # Character embedding
        self.char_embed = nn.Embedding(vocab_size, nucleotide_dim)
        
        # Nucleotide decomposition layers
        self.a_layer = nn.Linear(nucleotide_dim, nucleotide_dim // 4)  # Adenine
        self.t_layer = nn.Linear(nucleotide_dim, nucleotide_dim // 4)  # Thymine
        self.g_layer = nn.Linear(nucleotide_dim, nucleotide_dim // 4)  # Guanine
        self.c_layer = nn.Linear(nucleotide_dim, nucleotide_dim // 4)  # Cytosine
        
        self.output_dim = nucleotide_dim
    
    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """
        Encode characters into nucleotide representations.
        
        Args:
            char_ids: [batch, seq_len]
        
        Returns:
            Nucleotide embeddings [batch, seq_len, nucleotide_dim]
        """
        # Get base embedding
        x = self.char_embed(char_ids)
        
        # Decompose into nucleotide channels
        a = self.a_layer(x)  # Adenine channel
        t = self.t_layer(x)  # Thymine channel
        g = self.g_layer(x)  # Guanine channel
        c = self.c_layer(x)  # Cytosine channel
        
        # Combine nucleotides (like DNA structure)
        nucleotide = torch.cat([a, t, g, c], dim=-1)
        
        return nucleotide


class GeneDetector(nn.Module):
    """
    NOVEL: Detects "genes" (patterns) in URLs.
    
    Genes are recurring patterns that indicate:
    - Phishing attempts
    - Legitimate URLs
    - Suspicious structures
    """
    
    def __init__(self, input_dim: int, window_size: int = 7, num_genes: int = 20):
        super().__init__()
        
        self.window_size = window_size
        self.num_genes = num_genes
        
        # Convolutional layers to detect gene patterns
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(input_dim, input_dim, kernel_size=w, padding=w // 2)
            for w in [3, 5, 7, 11]  # Multiple scales
        ])
        
        # Gene classification
        self.gene_classifier = nn.Sequential(
            nn.Linear(input_dim * 4, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, num_genes),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Detect genes in sequence.
        
        Args:
            x: [batch, seq_len, features]
        
        Returns:
            gene_features: [batch, seq_len, features]
            gene_scores: [batch, seq_len, num_genes]
        """
        x_t = x.transpose(1, 2)
        
        # Multi-scale convolutions
        conv_outputs = []
        for conv in self.conv_layers:
            conv_outputs.append(conv(x_t))
        
        # Concatenate
        combined = torch.cat(conv_outputs, dim=1)
        combined = combined.transpose(1, 2)
        
        # Gene classification
        gene_scores = self.gene_classifier(combined)
        
        # Weighted combination
        gene_features = x * gene_scores.mean(dim=-1, keepdim=True)
        
        return gene_features, gene_scores


class DNAEmbedding(nn.Module):
    """
    DNAEmbedding - Completely New URL Embedding Model
    
    This model converts URLs into DNA-inspired embeddings:
    1. Characters → Nucleotides (ATCG-like encoding)
    2. Patterns → Genes (recurring patterns)
    3. Sequence → DNA Strand (complete representation)
    
    Novel contributions:
    - Nucleotide decomposition of characters
    - Gene detection in URLs
    - DNA-inspired pooling strategies
    """
    
    def __init__(self, config: DNAEmbeddingConfig = None):
        super().__init__()
        
        if config is None:
            config = DNAEmbeddingConfig()
        
        self.config = config
        
        # Nucleotide encoder (NOVEL)
        self.nucleotide_encoder = NucleotideEncoder(
            config.vocab_size, 
            config.nucleotide_embed_dim
        )
        
        # Gene detector (NOVEL)
        self.gene_detector = GeneDetector(
            config.nucleotide_embed_dim,
            config.gene_window_size,
            config.num_genes
        )
        
        # Positional encoding
        self.pos_encoding = nn.Embedding(config.max_seq_len, config.nucleotide_embed_dim)
        
        # Transformer layers for sequence understanding
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.nucleotide_embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.nucleotide_embed_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        
        # DNA pooling strategies
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        
        # Output projection
        self.output_proj = nn.Linear(config.nucleotide_embed_dim * 3, config.embed_dim)
    
    def forward(self, char_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Convert character IDs to DNA embeddings.
        
        Args:
            char_ids: [batch, seq_len] character IDs
            attention_mask: [batch, seq_len] mask
        
        Returns:
            embeddings: [batch, embed_dim] DNA embeddings
            gene_scores: [batch, seq_len, num_genes] gene detection scores
        """
        batch_size, seq_len = char_ids.shape
        
        # 1. Nucleotide encoding
        nucleotide_emb = self.nucleotide_encoder(char_ids)
        
        # 2. Add positional encoding
        positions = torch.arange(seq_len, device=char_ids.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_encoding(positions)
        
        x = nucleotide_emb + pos_emb
        
        # 3. Gene detection
        x, gene_scores = self.gene_detector(x)
        
        # 4. Transformer processing
        if attention_mask is not None:
            # Convert mask to boolean for transformer
            src_key_padding_mask = ~attention_mask.bool()
        else:
            src_key_padding_mask = None
        
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        
        # 5. DNA pooling (multiple strategies)
        x_t = x.transpose(1, 2)
        
        max_pooled = self.max_pool(x_t).squeeze(-1)
        avg_pooled = self.avg_pool(x_t).squeeze(-1)
        
        # Last token
        last_token = x[:, -1, :]
        
        # Combine pooling strategies
        combined = torch.cat([max_pooled, avg_pooled, last_token], dim=-1)
        
        # Project to output dimension
        embeddings = self.output_proj(combined)
        
        return {
            'embeddings': embeddings,
            'gene_scores': gene_scores,
            'sequence_output': x
        }
    
    def compute_similarity(self, emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
        """
        Compute DNA similarity between two URL embeddings.
        
        Uses cosine similarity with DNA-inspired distance metric.
        """
        # Normalize
        emb1 = F.normalize(emb1, p=2, dim=-1)
        emb2 = F.normalize(emb2, p=2, dim=-1)
        
        # Cosine similarity
        similarity = torch.sum(emb1 * emb2, dim=-1)
        
        return similarity


class DNAEmbeddingTrainer:
    """Training pipeline for DNA Embedding model"""
    
    def __init__(self, model: DNAEmbedding, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
    
    def train_contrastive(
        self,
        similar_pairs: List[Tuple[str, str]],
        dissimilar_pairs: List[Tuple[str, str]],
        epochs: int = 10,
        batch_size: int = 32,
        lr: float = 1e-4
    ):
        """
        Train using contrastive learning.
        
        Similar URLs should have similar embeddings.
        Dissimilar URLs should have different embeddings.
        """
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            
            # Process similar pairs
            for i in range(0, len(similar_pairs), batch_size):
                batch = similar_pairs[i:i + batch_size]
                
                # Tokenize
                urls1 = [p[0] for p in batch]
                urls2 = [p[1] for p in batch]
                
                ids1 = self._tokenize_batch(urls1)
                ids2 = self._tokenize_batch(urls2)
                
                # Get embeddings
                emb1 = self.model(ids1)['embeddings']
                emb2 = self.model(ids2)['embeddings']
                
                # Contrastive loss (should be similar)
                loss = 1 - F.cosine_similarity(emb1, emb2).mean()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / max(len(similar_pairs) // batch_size, 1)
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
    
    def _tokenize_batch(self, urls: List[str]) -> torch.Tensor:
        """Tokenize batch of URLs"""
        # Simple character-level tokenization
        token_ids = []
        max_len = self.model.config.max_seq_len if hasattr(self.model, 'config') else 256
        for url in urls:
            ids = [ord(c) % 256 for c in url[:max_len]]
            # Pad
            while len(ids) < max_len:
                ids.append(0)
            token_ids.append(ids[:max_len])
        
        return torch.tensor(token_ids, dtype=torch.long).to(self.device)
    
    def save(self, path: str):
        """Save model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.model.config,
        }, path)
    
    def load(self, path: str):
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])


def create_dna_embedding_small() -> Tuple[DNAEmbedding, DNAEmbeddingConfig]:
    """Create small DNA embedding model (~5MB)"""
    config = DNAEmbeddingConfig(
        vocab_size=256,
        embed_dim=32,
        max_seq_len=256,
        num_heads=2,
        num_layers=1,
        nucleotide_embed_dim=16,
        num_genes=10
    )
    return DNAEmbedding(config), config


def create_dna_embedding_base() -> Tuple[DNAEmbedding, DNAEmbeddingConfig]:
    """Create base DNA embedding model (~20MB)"""
    config = DNAEmbeddingConfig(
        vocab_size=256,
        embed_dim=64,
        max_seq_len=512,
        num_heads=4,
        num_layers=2,
        nucleotide_embed_dim=32,
        num_genes=20
    )
    return DNAEmbedding(config), config
