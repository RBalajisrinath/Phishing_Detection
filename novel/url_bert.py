"""
URL-BERT: Custom Transformer Pre-trained on URL Sequences
=========================================================
A BERT-like model trained specifically on URL patterns.
This is YOUR OWN LLM - not a generic model applied to URLs.

Architecture:
- Character-level tokenization for URLs
- Smaller than BERT-base (256 hidden, 4 heads, 4 layers)
- Pre-trained using Masked URL Prediction
- Fine-tuned for Phishing Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
import random
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass


@dataclass
class URLBertConfig:
    """Configuration for URL-BERT model"""
    vocab_size: int = 10000  # URL character vocabulary
    max_position_embeddings: int = 512  # Max URL length
    hidden_size: int = 256
    num_attention_heads: int = 4
    num_hidden_layers: int = 4
    intermediate_size: int = 512
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    type_vocab_size: int = 2
    pad_token_id: int = 0
    cls_token_id: int = 1
    sep_token_id: int = 2
    mask_token_id: int = 3


class URLTokenizer:
    """
    Character-level tokenizer for URLs.
    Maps URL characters to token IDs.
    """
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        
        # Special tokens
        self.special_tokens = {
            '[PAD]': 0,
            '[CLS]': 1,
            '[SEP]': 2,
            '[MASK]': 3,
            '[UNK]': 4,
        }
        
        # Character vocabulary (built from URL corpus)
        self.char_vocab = {}
        self.inverse_vocab = {}
        
        # Initialize with common URL characters
        self._init_vocab()
    
    def _init_vocab(self):
        """Initialize vocabulary with common URL characters"""
        idx = len(self.special_tokens)
        
        # Lowercase letters
        for c in 'abcdefghijklmnopqrstuvwxyz':
            if idx < self.vocab_size:
                self.char_vocab[c] = idx
                self.inverse_vocab[idx] = c
                idx += 1
        
        # Uppercase letters
        for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            if idx < self.vocab_size:
                self.char_vocab[c] = idx
                self.inverse_vocab[idx] = c
                idx += 1
        
        # Digits
        for c in '0123456789':
            if idx < self.vocab_size:
                self.char_vocab[c] = idx
                self.inverse_vocab[idx] = c
                idx += 1
        
        # Special characters common in URLs
        special_chars = '.-_~:/?#[]@!$&\'()*+,;=%+'
        for c in special_chars:
            if idx < self.vocab_size:
                self.char_vocab[c] = idx
                self.inverse_vocab[idx] = c
                idx += 1
    
    def encode(self, text: str, max_length: int = 512) -> List[int]:
        """Encode text to token IDs"""
        tokens = [self.special_tokens['[CLS]']]
        
        for char in text[:max_length - 2]:  # Leave room for CLS and SEP
            token_id = self.char_vocab.get(char, self.special_tokens['[UNK]'])
            tokens.append(token_id)
        
        tokens.append(self.special_tokens['[SEP]'])
        
        # Pad to max_length
        while len(tokens) < max_length:
            tokens.append(self.special_tokens['[PAD]'])
        
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text"""
        chars = []
        for token_id in token_ids:
            if token_id in self.special_tokens.values():
                continue
            if token_id in self.inverse_vocab:
                chars.append(self.inverse_vocab[token_id])
        return ''.join(chars)
    
    def build_vocab_from_corpus(self, urls: List[str]):
        """Build vocabulary from a corpus of URLs"""
        char_counts = {}
        for url in urls:
            for char in url:
                char_counts[char] = char_counts.get(char, 0) + 1
        
        # Sort by frequency and take top vocab_size - len(special_tokens)
        sorted_chars = sorted(char_counts.items(), key=lambda x: x[1], reverse=True)
        
        idx = len(self.special_tokens)
        for char, _ in sorted_chars[:self.vocab_size - len(self.special_tokens)]:
            if char not in self.char_vocab:
                self.char_vocab[char] = idx
                self.inverse_vocab[idx] = char
                idx += 1


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, config: URLBertConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, x, attention_mask=None):
        batch_size, seq_len, _ = x.size()
        
        # Linear projections
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(attention_mask == 0, float('-inf'))
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        # Apply attention to values
        context = torch.matmul(attention_probs, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward"""
    
    def __init__(self, config: URLBertConfig):
        super().__init__()
        self.attention = MultiHeadSelfAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, config.hidden_size),
            nn.Dropout(config.hidden_dropout_prob)
        )
    
    def forward(self, x, attention_mask=None):
        # Self-attention with residual connection
        attended = self.attention(x, attention_mask)
        x = self.layer_norm1(x + attended)
        
        # Feed-forward with residual connection
        fed_forward = self.feed_forward(x)
        x = self.layer_norm2(x + fed_forward)
        
        return x


class URLBert(nn.Module):
    """
    URL-BERT: Custom BERT model pre-trained on URL sequences.
    
    This is a purpose-built transformer for URL analysis,
    not a general-purpose model applied to URLs.
    """
    
    def __init__(self, config: URLBertConfig = None):
        super().__init__()
        
        if config is None:
            config = URLBertConfig()
        
        self.config = config
        
        # Embeddings
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_hidden_layers)
        ])
        
        # Pre-training head (Masked Language Model)
        self.mlm_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.vocab_size)
        )
        
        # Classification head (Phishing Detection)
        self.classification_head = nn.Linear(config.hidden_size, 2)
        
        # Pooler
        self.pooler = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh()
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        task: str = 'classification'
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            token_type_ids: Token type IDs [batch_size, seq_len]
            labels: Labels for loss computation
            task: 'pretraining' or 'classification'
        
        Returns:
            Dictionary with logits, loss, etc.
        """
        batch_size, seq_len = input_ids.size()
        
        # Create position IDs
        position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        # Default token type IDs
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        
        # Create attention mask if not provided
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()
        
        # Embeddings
        token_embeds = self.token_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        type_embeds = self.token_type_embeddings(token_type_ids)
        
        embeddings = token_embeds + position_embeds + type_embeds
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        # Expand attention mask for attention heads
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        attention_mask = attention_mask.expand(-1, -1, seq_len, -1)
        
        # Transformer layers
        hidden_states = embeddings
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        # Pooler (use CLS token)
        pooled_output = self.pooler(hidden_states[:, 0])
        
        outputs = {'hidden_states': hidden_states, 'pooled_output': pooled_output}
        
        if task == 'pretraining':
            # Masked Language Model prediction
            mlm_logits = self.mlm_head(hidden_states)
            outputs['mlm_logits'] = mlm_logits
            
            if labels is not None:
                loss_fn = nn.CrossEntropyLoss(ignore_index=self.config.pad_token_id)
                mlm_loss = loss_fn(mlm_logits.view(-1, self.config.vocab_size), labels.view(-1))
                outputs['loss'] = mlm_loss
        
        elif task == 'classification':
            # Phishing classification
            cls_logits = self.classification_head(pooled_output)
            outputs['logits'] = cls_logits
            
            if labels is not None:
                loss_fn = nn.CrossEntropyLoss()
                cls_loss = loss_fn(cls_logits, labels)
                outputs['loss'] = cls_loss
        
        return outputs


class URLDataset(Dataset):
    """Dataset for URL sequences"""
    
    def __init__(self, urls: List[str], labels: Optional[List[int]] = None,
                 tokenizer: URLTokenizer = None, max_length: int = 512):
        self.urls = urls
        self.labels = labels
        self.max_length = max_length
        
        if tokenizer is None:
            self.tokenizer = URLTokenizer()
        else:
            self.tokenizer = tokenizer
    
    def __len__(self):
        return len(self.urls)
    
    def __getitem__(self, idx):
        url = self.urls[idx]
        tokens = self.tokenizer.encode(url, self.max_length)
        
        item = {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'attention_mask': torch.tensor(
                [1 if t != 0 else 0 for t in tokens], dtype=torch.long
            )
        }
        
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return item


class URLBertTrainer:
    """
    Training pipeline for URL-BERT.
    Supports both pre-training (MLM) and fine-tuning (classification).
    """
    
    def __init__(self, model: URLBert, tokenizer: URLTokenizer, device: str = 'cpu'):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
    
    def pretrain(
        self,
        url_corpus: List[str],
        epochs: int = 10,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        mask_prob: float = 0.15
    ):
        """
        Pre-train URL-BERT using Masked URL Prediction.
        
        Args:
            url_corpus: List of URLs for pre-training
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            mask_prob: Probability of masking tokens
        """
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        dataset = URLDataset(url_corpus, tokenizer=self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Create masked input and labels
                masked_input, labels = self._create_masked_input(
                    input_ids, mask_prob
                )
                
                # Forward pass
                outputs = self.model(
                    masked_input,
                    attention_mask=attention_mask,
                    labels=labels,
                    task='pretraining'
                )
                
                loss = outputs['loss']
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
    
    def _create_masked_input(
        self,
        input_ids: torch.Tensor,
        mask_prob: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create masked input for MLM pre-training"""
        masked_input = input_ids.clone()
        labels = input_ids.clone()
        
        # Create mask
        mask = torch.rand(input_ids.shape, device=self.device) < mask_prob
        
        # Don't mask special tokens
        special_tokens = [0, 1, 2, 3, 4]  # PAD, CLS, SEP, MASK, UNK
        for token_id in special_tokens:
            mask = mask & (input_ids != token_id)
        
        # Apply mask
        masked_input[mask] = 3  # MASK token ID
        
        # Labels: -100 for non-masked tokens (ignored in loss)
        labels[~mask] = -100
        
        return masked_input, labels
    
    def finetune(
        self,
        train_urls: List[str],
        train_labels: List[int],
        val_urls: Optional[List[str]] = None,
        val_labels: Optional[List[int]] = None,
        epochs: int = 10,
        batch_size: int = 32,
        learning_rate: float = 2e-5
    ):
        """
        Fine-tune URL-BERT for phishing classification.
        
        Args:
            train_urls: Training URLs
            train_labels: Training labels (0=legitimate, 1=phishing)
            val_urls: Validation URLs
            val_labels: Validation labels
            epochs: Number of epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        train_dataset = URLDataset(train_urls, train_labels, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    task='classification'
                )
                
                loss = outputs['loss']
                logits = outputs['logits']
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                # Calculate accuracy
                predictions = torch.argmax(logits, dim=-1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
            
            accuracy = correct / total if total > 0 else 0
            avg_loss = total_loss / len(train_loader)
            
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
    
    def predict(self, urls: List[str]) -> List[Dict]:
        """
        Predict phishing probability for URLs.
        
        Args:
            urls: List of URLs to classify
            
        Returns:
            List of predictions with probabilities
        """
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for url in urls:
                tokens = self.tokenizer.encode(url)
                input_ids = torch.tensor([tokens], dtype=torch.long).to(self.device)
                attention_mask = torch.tensor(
                    [[1 if t != 0 else 0 for t in tokens]], dtype=torch.long
                ).to(self.device)
                
                outputs = self.model(input_ids, attention_mask=attention_mask, task='classification')
                logits = outputs['logits']
                probs = F.softmax(logits, dim=-1)
                
                pred_class = torch.argmax(probs, dim=-1).item()
                confidence = probs[0][pred_class].item()
                
                predictions.append({
                    'url': url,
                    'prediction': 'phishing' if pred_class == 1 else 'legitimate',
                    'confidence': confidence,
                    'phishing_probability': probs[0][1].item()
                })
        
        return predictions
    
    def save_model(self, path: str):
        """Save model and tokenizer"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.model.config,
            'tokenizer': {
                'char_vocab': self.tokenizer.char_vocab,
                'inverse_vocab': self.tokenizer.inverse_vocab,
            }
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model and tokenizer"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.tokenizer.char_vocab = checkpoint['tokenizer']['char_vocab']
        self.tokenizer.inverse_vocab = checkpoint['tokenizer']['inverse_vocab']
        
        print(f"Model loaded from {path}")


def create_url_bert_small() -> Tuple[URLBert, URLBertConfig]:
    """Create a small URL-BERT model (fast, ~50MB)"""
    config = URLBertConfig(
        vocab_size=10000,
        max_position_embeddings=256,
        hidden_size=256,
        num_attention_heads=4,
        num_hidden_layers=4,
        intermediate_size=512
    )
    model = URLBert(config)
    return model, config


def create_url_bert_base() -> Tuple[URLBert, URLBertConfig]:
    """Create a base URL-BERT model (better quality, ~150MB)"""
    config = URLBertConfig(
        vocab_size=10000,
        max_position_embeddings=512,
        hidden_size=512,
        num_attention_heads=8,
        num_hidden_layers=8,
        intermediate_size=1024
    )
    model = URLBert(config)
    return model, config
