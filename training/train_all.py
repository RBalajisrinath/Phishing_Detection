"""
Training Script for PhishGuard AI
==================================
Trains all components:
1. URL-BERT (pre-training + fine-tuning)
2. DNA Pattern Indexing
3. RAG Knowledge Base Building
"""

import os
import sys
import pandas as pd
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from novel.url_bert import URLBert, URLBertConfig, URLTokenizer, URLBertTrainer, create_url_bert_small
from novel.phish_rag import PhishRAG
from novel.dna_encoder import PhishingDNAEncoder


def train_url_bert():
    """Train URL-BERT model"""
    print("=" * 60)
    print("Training URL-BERT Model")
    print("=" * 60)
    
    # Load dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset_phishing.csv')
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return
    
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # Extract URLs
    urls = df['url'].tolist()
    labels = [1 if s == 'phishing' else 0 for s in df['status'].tolist()]
    
    print(f"Loaded {len(urls)} URLs")
    print(f"Phishing: {sum(labels)}, Legitimate: {len(labels) - sum(labels)}")
    
    # Create model
    print("\nCreating URL-BERT model...")
    model, config = create_url_bert_small()
    tokenizer = URLTokenizer()
    
    # Build vocabulary from corpus
    print("Building vocabulary...")
    tokenizer.build_vocab_from_corpus(urls)
    
    # Create trainer
    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    trainer = URLBertTrainer(model, tokenizer, device=device)
    
    # Phase 1: Pre-training (Masked URL Prediction)
    print("\n--- Phase 1: Pre-training URL-BERT ---")
    print("Training on URL corpus with Masked Language Model...")
    
    # Use a subset for pre-training (full corpus would take longer)
    pretrain_urls = urls[:5000]  # Use first 5000 URLs
    trainer.pretrain(
        pretrain_urls,
        epochs=5,
        batch_size=16,
        learning_rate=1e-4,
        mask_prob=0.15
    )
    
    # Save pre-trained model
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    pretrain_path = os.path.join(models_dir, 'url_bert_pretrained.pt')
    trainer.save_model(pretrain_path)
    
    # Phase 2: Fine-tuning (Phishing Classification)
    print("\n--- Phase 2: Fine-tuning for Phishing Detection ---")
    
    # Split data
    train_size = int(0.8 * len(urls))
    train_urls = urls[:train_size]
    train_labels = labels[:train_size]
    
    trainer.finetune(
        train_urls,
        train_labels,
        epochs=10,
        batch_size=32,
        learning_rate=2e-5
    )
    
    # Save fine-tuned model
    finetune_path = os.path.join(models_dir, 'url_bert_finetuned.pt')
    trainer.save_model(finetune_path)
    
    print("\nURL-BERT training complete!")
    print(f"Models saved to {models_dir}")


def build_rag_knowledge_base():
    """Build RAG knowledge base from dataset"""
    print("\n" + "=" * 60)
    print("Building RAG Knowledge Base")
    print("=" * 60)
    
    # Load dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset_phishing.csv')
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return
    
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # Initialize RAG
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    rag = PhishRAG(data_dir=data_dir)
    
    # Index dataset
    print("Indexing URLs into RAG...")
    rag.index_dataset(data_path)
    
    # Print statistics
    stats = rag.get_statistics()
    print(f"\nKnowledge Base Statistics:")
    print(f"  DNA Patterns: {stats['dna_patterns']}")
    print(f"  DNA Index Size: {stats['dna_index_size']}")
    
    print("\nRAG knowledge base built successfully!")


def build_dna_index():
    """Build DNA pattern index"""
    print("\n" + "=" * 60)
    print("Building DNA Pattern Index")
    print("=" * 60)
    
    # Load dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset_phishing.csv')
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return
    
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # Initialize DNA encoder
    encoder = PhishingDNAEncoder()
    
    # Encode sample URLs
    print("Encoding URLs to DNA...")
    sample_urls = df['url'].head(1000).tolist()  # Sample first 1000
    
    dna_patterns = []
    for i, url in enumerate(sample_urls):
        dna = encoder.encode(url)
        pattern = encoder.to_json(dna)
        pattern['status'] = df.iloc[i]['status']
        dna_patterns.append(pattern)
        
        if (i + 1) % 100 == 0:
            print(f"  Encoded {i + 1}/{len(sample_urls)} URLs")
    
    # Save patterns
    import json
    patterns_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'dna_patterns')
    os.makedirs(patterns_dir, exist_ok=True)
    
    patterns_path = os.path.join(patterns_dir, 'patterns.json')
    with open(patterns_path, 'w') as f:
        json.dump(dna_patterns, f, indent=2)
    
    print(f"\nSaved {len(dna_patterns)} DNA patterns to {patterns_path}")


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("PhishGuard AI - Training Pipeline")
    print(f"Started at: {datetime.now().isoformat()}")
    print("=" * 60)
    
    # Step 1: Build DNA index
    build_dna_index()
    
    # Step 2: Build RAG knowledge base
    build_rag_knowledge_base()
    
    # Step 3: Train URL-BERT
    train_url_bert()
    
    print("\n" + "=" * 60)
    print("Training Pipeline Complete!")
    print(f"Finished at: {datetime.now().isoformat()}")
    print("=" * 60)


if __name__ == '__main__':
    main()
