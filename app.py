"""
PhishGuard AI - Main Application
================================
Advanced phishing detection using:
- Phishing DNA Encoder (novel)
- URL-BERT (custom transformer)
- PhishRAG (multi-modal RAG)
- Threat Evolution Engine
- DNA Explainer (explainable AI)

SECURITY FEATURES:
- JWT Authentication
- Rate Limiting
- Input Validation & Sanitization
- API Key Authentication
- Security Headers
- Audit Logging
"""

import os
import sys
import secrets
import torch
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory, g

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from novel.dna_encoder import PhishingDNAEncoder
from novel.phish_rag import PhishRAG
from novel.evolution_engine import ThreatEvolutionEngine
from novel.explainer import DNAExplainer
from core.feature_extractor import FeatureExtractor
from core.predictor import PhishingPredictor
from core.real_analyzer import RealPhishingAnalyzer, create_analyzer

# Security module
from core.security import (
    SecurityConfig, rate_limiter,
    audit_logger, InputValidator,
    rate_limit, validate_url_input,
    add_security_headers, log_request
)

# NEW: Custom models
from novel.phish_llm import (
    PhishLLM, PhishLLMConfig, ThreatTokenizer,
    PhishLLMTrainer, create_phish_llm_small
)
from novel.dna_embeddings import (
    DNAEmbedding, DNAEmbeddingConfig,
    create_dna_embedding_small
)
from novel.phish_rag_v2 import PhishRAGv2, create_phish_rag_v2

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'phishguard-ai-secret-key'

# Initialize components
print("=" * 70)
print("Initializing PhishGuard AI with NEW Custom Models...")
print("=" * 70)

# DNA Encoder
print("[1/8] Loading Phishing DNA Encoder...")
dna_encoder = PhishingDNAEncoder()

# Feature Extractor
print("[2/8] Loading Feature Extractor...")
feature_extractor = FeatureExtractor()

# ML Predictor (existing)
print("[3/8] Loading ML Predictor...")
predictor = PhishingPredictor(models_dir="models")

# PhishRAG (original)
print("[4/8] Loading PhishRAG System...")
data_dir = os.path.join(os.path.dirname(__file__), 'data')
phish_rag = PhishRAG(data_dir=data_dir)

# Evolution Engine
print("[5/8] Loading Threat Evolution Engine...")
evolution_engine = ThreatEvolutionEngine(data_dir=data_dir)

# DNA Explainer
print("[6/8] Loading DNA Explainer...")
explainer = DNAExplainer()

# NEW: PhishLLM
print("[7/8] Loading PhishLLM (Custom Language Model)...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
phish_llm_model, phish_llm_config = create_phish_llm_small()
phish_llm_tokenizer = ThreatTokenizer()
phish_llm_trainer = PhishLLMTrainer(phish_llm_model, phish_llm_tokenizer, device=device)

# Try to load pre-trained weights
phish_llm_path = os.path.join('models', 'phish_llm_finetuned.pt')
if os.path.exists(phish_llm_path):
    try:
        phish_llm_trainer.load(phish_llm_path)
        print("   Loaded pre-trained PhishLLM")
    except Exception as e:
        print(f"   Could not load pre-trained weights: {e}")

# NEW: DNA Embeddings
print("[8/8] Loading DNA Embeddings (Novel URL Embeddings)...")
dna_embed_model, dna_embed_config = create_dna_embedding_small()
dna_embed_trainer = None  # Will be initialized when needed

# Try to load pre-trained weights
dna_embed_path = os.path.join('models', 'dna_embeddings.pt')
if os.path.exists(dna_embed_path):
    try:
        # Initialize trainer and load
        from novel.dna_embeddings import DNAEmbeddingTrainer
        dna_embed_trainer = DNAEmbeddingTrainer(dna_embed_model, device=device)
        dna_embed_trainer.load(dna_embed_path)
        print("   Loaded pre-trained DNA Embeddings")
    except Exception as e:
        print(f"   Could not load pre-trained weights: {e}")

# NEW: PhishRAG v2
print("   Loading PhishRAG v2 (New RAG Architecture)...")
phish_rag_v2 = create_phish_rag_v2()

# Real Phishing Analyzer
print("   Loading Real Phishing Analyzer...")
real_analyzer = create_analyzer()

print("=" * 70)
print("PhishGuard AI initialized successfully!")
print("=" * 70)


# ============================================================================
# Global Security Headers (applies to ALL responses)
# ============================================================================

@app.after_request
def add_global_security_headers(response):
    """Add security headers to every response"""
    for header, value in SecurityConfig.SECURITY_HEADERS.items():
        response.headers[header] = value
    
    # Add rate limit headers if available
    if hasattr(g, 'rate_limit_headers'):
        for key, value in g.rate_limit_headers.items():
            response.headers[key] = value
    
    return response


@app.route('/')
@add_security_headers
def home():
    """Main page"""
    return render_template('index.html')


@app.route('/static/<path:filename>')
@add_security_headers
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)


@app.route('/analyze', methods=['POST'])
@rate_limit
@validate_url_input
@add_security_headers
@log_request
def analyze_url():
    """
    Real phishing analysis of a URL.
    Uses multiple techniques for accurate detection.
    Security: Rate limited, input validated, audit logged.
    """
    try:
        url = g.validated_data['url']
        
        print(f"\nAnalyzing: {url}")
        
        # Run real analysis
        result = real_analyzer.analyze(url)

        # ML model prediction (RNN/URL-BERT/DNA features when available)
        ml_prediction = None
        try:
            dna_sequence = dna_encoder.encode(url)
            ml_prediction = predictor.predict_combined(url, dna_features=dna_sequence.to_feature_vector())
            result['ml_prediction'] = ml_prediction
        except Exception as ml_error:
            result['ml_prediction'] = {'available': False, 'error': str(ml_error)}
            dna_sequence = dna_encoder.encode(url)
        
        # Add DNA encoding
        result['dna'] = {
            'sequence': dna_sequence.full_sequence[:100],
            'mutation_score': dna_sequence.mutation_score,
            'entropy_profile': round(dna_sequence.entropy_profile, 4),
            'gene_count': dna_sequence.gene_count,
            'suspicious_genes': len(dna_sequence.suspicious_genes),
            'genes': [{'name': g.name, 'sequence': g.sequence, 'suspiciousness': round(g.suspiciousness, 3), 'type': g.gene_type} for g in dna_sequence.genes]
        }
        
        # Track evolution
        pattern_id = evolution_engine.track_pattern(url)
        result['evolution'] = {'pattern_id': pattern_id}
        
        # Log analysis
        audit_logger.log_analysis(
            url=url,
            verdict=result['verdict'],
            confidence=result['confidence'],
            client_ip=request.remote_addr,
            user_id=getattr(g, 'user_id', None)
        )
        
        print(f"Result: {result['verdict']} (Confidence: {result['confidence']:.1%})")
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/quick-check', methods=['POST'])
@rate_limit
@validate_url_input
@add_security_headers
@log_request
def quick_check():
    """
    Quick phishing check using Real Analyzer.
    Uses multiple techniques for fast, accurate prediction.
    Security: Rate limited, input validated, audit logged.
    """
    try:
        url = g.validated_data['url']
        
        # Run quick analysis
        result = real_analyzer.analyze(url)

        # Optional ML prediction
        ml_prediction = None
        try:
            dna_sequence = dna_encoder.encode(url)
            ml_prediction = predictor.predict_combined(url, dna_features=dna_sequence.to_feature_vector())
        except Exception:
            ml_prediction = None
        
        # Log analysis
        audit_logger.log_analysis(
            url=url,
            verdict=result['verdict'],
            confidence=result['confidence'],
            client_ip=request.remote_addr,
            user_id=getattr(g, 'user_id', None)
        )
        
        response = {
            'url': url,
            'verdict': result['verdict'],
            'confidence': result['confidence'],
            'risk_score': result['confidence'],
            'risk_level': result['risk_level'],
            'model_used': 'Rule-based + LLM Analysis (+ ML predictor when available)'
        }
        if ml_prediction:
            response['ml_prediction'] = ml_prediction
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/analyze-embeddings', methods=['POST'])
def analyze_embeddings():
    """
    Get DNA embeddings for a URL.
    
    Uses the novel DNA-inspired embedding model.
    """
    try:
        data = request.get_json()
        url = data.get('url', '').strip()
        
        if not url:
            return jsonify({'error': 'URL is required'}), 400
        
        # Tokenize URL
        char_ids = torch.tensor([
            [ord(c) % 256 for c in url[:512]]
        ], dtype=torch.long)
        
        # Pad
        if char_ids.size(1) < 512:
            padding = torch.zeros(1, 512 - char_ids.size(1), dtype=torch.long)
            char_ids = torch.cat([char_ids, padding], dim=1)
        
        # Get embeddings
        with torch.no_grad():
            output = dna_embed_model(char_ids)
            embedding = output['embeddings'].numpy()[0].tolist()
            gene_scores = output['gene_scores'].mean(dim=1).numpy()[0].tolist()
        
        return jsonify({
            'url': url,
            'embedding': embedding[:20],  # First 20 dimensions for display
            'embedding_full_dim': len(embedding),
            'gene_scores': gene_scores,
            'model': 'DNA Embeddings (Novel Architecture)'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# WAF Protection Endpoint
# ============================================================================

@app.route('/waf/scan', methods=['POST'])
@rate_limit
@add_security_headers
@log_request
def waf_scan():
    """
    WAF-style security scan for URLs.
    Detects SQL injection, XSS, path traversal, and other attack patterns.
    Scans raw input BEFORE sanitization.
    """
    try:
        from core.waf import WAFScanner
        waf = WAFScanner()
        
        # Get raw input (before validation/sanitization)
        data = request.get_json()
        if not data or 'url' not in data:
            return jsonify({'error': 'URL is required'}), 400
        
        raw_url = data['url'].strip()
        
        # Scan the raw URL for attacks
        result = waf.scan_url(raw_url)
        
        # Also run phishing detection
        from core.real_analyzer import create_analyzer
        analyzer = create_analyzer()
        
        # Normalize for phishing check
        check_url = raw_url
        if not check_url.startswith(('http://', 'https://')):
            check_url = 'http://' + check_url
        
        phishing_result = analyzer.analyze(check_url)
        
        result['phishing'] = {
            'verdict': phishing_result['verdict'],
            'confidence': phishing_result['confidence'],
            'risk_level': phishing_result['risk_level']
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# Security Info Endpoint
# ============================================================================

@app.route('/security/info', methods=['GET'])
@add_security_headers
def security_info():
    """Get security configuration info"""
    return jsonify({
        'waf_protection': {
            'enabled': True,
            'sql_injection': True,
            'xss_protection': True,
            'path_traversal': True,
            'command_injection': True,
            'ssrf_protection': True
        },
        'rate_limiting': {
            'enabled': True,
            'window': f'{SecurityConfig.RATE_LIMIT_WINDOW} seconds',
            'max_requests': SecurityConfig.RATE_LIMIT_MAX_REQUESTS,
            'max_analysis': SecurityConfig.RATE_LIMIT_ANALYZE_MAX
        },
        'input_validation': {
            'max_url_length': SecurityConfig.MAX_URL_LENGTH,
            'allowed_schemes': SecurityConfig.ALLOWED_SCHEMES
        },
        'detection': {
            'dataset_size': 11430,
            'features': 87,
            'note': 'Evaluation metrics depend on the trained model/dataset split; see README/training scripts.'
        }
    })


@app.route('/evolution-report', methods=['GET'])
def evolution_report():
    """Get threat evolution report"""
    try:
        report = evolution_engine.get_evolution_report()
        return jsonify(report)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("PhishGuard AI - Starting Server...")
    print("=" * 70)
    print("Access the application at: http://localhost:5000")
    print()
    print("MODELS LOADED:")
    print("- Rule-based phishing detection")
    print("- Feature extraction (87 features)")
    print("- Ollama LLM analysis (llama3.2:1b)")
    print("- DNA Encoder (novel)")
    print("- PhishLLM (custom)")
    print("- DNA Embeddings (novel)")
    print("=" * 70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
