"""
Phishing Predictor - Multi-Model Prediction Engine
===================================================
Combines predictions from:
1. Existing RNN model (TensorFlow/Keras)
2. URL-BERT model (PyTorch)
3. DNA-based scoring
4. RAG-enhanced analysis
"""

import numpy as np
from typing import Dict, Optional
import os


class PhishingPredictor:
    """
    Multi-model phishing prediction engine.
    
    Combines multiple prediction sources:
    - RNN model (existing)
    - URL-BERT (custom transformer)
    - DNA encoder (novel)
    - RAG analysis
    """
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.rnn_model = None
        self.url_bert = None
        self.scaler = None
        self.tokenizer = None
        
        self._load_models()
    
    def _resolve_path(self, *candidates):
        """Return the first existing path from candidates."""
        for path in candidates:
            if path and os.path.exists(path):
                return path
        return None

    def _load_models(self):
        """Load all available models"""
        root_dir = os.path.dirname(self.models_dir) if os.path.basename(self.models_dir).lower() == "models" else "."

        # Try to load RNN model
        rnn_path = self._resolve_path(
            os.path.join(self.models_dir, "rnn_phishing_model.h5"),
            os.path.join(root_dir, "rnn_phishing_model.h5"),
            "rnn_phishing_model.h5",
        )
        if rnn_path:
            try:
                try:
                    import keras
                except Exception:
                    from tensorflow import keras
                self.rnn_model = keras.saving.load_model(rnn_path)
                print(f"RNN model loaded successfully ({rnn_path})")
            except Exception as e:
                print(f"Could not load RNN model: {e}")

        # Try to load scaler
        scaler_path = self._resolve_path(
            os.path.join(self.models_dir, "scaler.pkl"),
            os.path.join(root_dir, "scaler.pkl"),
            "scaler.pkl",
        )
        if scaler_path:
            try:
                import joblib
                with open(scaler_path, 'rb') as f:
                    self.scaler = joblib.load(f)
                print(f"Scaler loaded successfully ({scaler_path})")
            except Exception as e:
                print(f"Could not load scaler: {e}")

        # Try to load tokenizer
        tokenizer_path = self._resolve_path(
            os.path.join(self.models_dir, "tokenizer.pkl"),
            os.path.join(root_dir, "tokenizer.pkl"),
            "tokenizer.pkl",
        )
        if tokenizer_path:
            try:
                import joblib
                with open(tokenizer_path, 'rb') as f:
                    self.tokenizer = joblib.load(f)
                print(f"Tokenizer loaded successfully ({tokenizer_path})")
            except Exception as e:
                print(f"Could not load tokenizer: {e}")

        # Try to load URL-BERT
        bert_path = self._resolve_path(
            os.path.join(self.models_dir, "url_bert_finetuned.pt"),
            os.path.join(root_dir, "url_bert_finetuned.pt"),
            "url_bert_finetuned.pt",
        )
        if bert_path:
            try:
                import torch
                from novel.url_bert import URLBert, URLBertConfig

                checkpoint = torch.load(bert_path, map_location='cpu', weights_only=False)
                config = URLBertConfig(**checkpoint.get('config', {}))
                self.url_bert = URLBert(config)
                self.url_bert.load_state_dict(checkpoint['model_state_dict'])
                self.url_bert.eval()
                print(f"URL-BERT model loaded successfully ({bert_path})")
            except Exception as e:
                print(f"Could not load URL-BERT: {e}")
    
    def predict_rnn(self, url: str) -> Dict:
        """Predict using RNN model"""
        if self.rnn_model is None:
            return {'available': False}
        
        try:
            from keras.preprocessing.sequence import pad_sequences
            
            # Tokenize
            if self.tokenizer:
                tokenized = self.tokenizer.texts_to_sequences([url])
                padded = pad_sequences(tokenized, maxlen=100)
            else:
                return {'available': False, 'error': 'No tokenizer'}
            
            # Extract structured features
            features = self._extract_structured_features(url)
            
            # Scale features
            if self.scaler:
                features = self.scaler.transform(features)
            
            # Predict
            prediction = self.rnn_model.predict(
                {'text_input': padded, 'structured_input': features},
                verbose=0
            )
            
            probability = float(prediction[0][0])
            
            return {
                'available': True,
                'prediction': 'phishing' if probability > 0.5 else 'legitimate',
                'probability': probability,
                'confidence': abs(probability - 0.5) * 2  # Normalize to 0-1
            }
            
        except Exception as e:
            return {'available': False, 'error': str(e)}
    
    def predict_url_bert(self, url: str) -> Dict:
        """Predict using URL-BERT model"""
        if self.url_bert is None:
            return {'available': False}
        
        try:
            import torch
            from novel.url_bert import URLTokenizer
            
            tokenizer = URLTokenizer()
            tokens = tokenizer.encode(url)
            
            input_ids = torch.tensor([tokens], dtype=torch.long)
            attention_mask = torch.tensor(
                [[1 if t != 0 else 0 for t in tokens]], dtype=torch.long
            )
            
            with torch.no_grad():
                outputs = self.url_bert(
                    input_ids,
                    attention_mask=attention_mask,
                    task='classification'
                )
            
            logits = outputs['logits']
            probs = torch.softmax(logits, dim=-1)
            
            phishing_prob = probs[0][1].item()
            
            return {
                'available': True,
                'prediction': 'phishing' if phishing_prob > 0.5 else 'legitimate',
                'probability': phishing_prob,
                'confidence': abs(phishing_prob - 0.5) * 2
            }
            
        except Exception as e:
            return {'available': False, 'error': str(e)}
    
    def _extract_structured_features(self, url: str) -> np.ndarray:
        """Extract structured features for RNN model"""
        from urllib.parse import urlparse
        import re
        import math
        
        try:
            parsed = urlparse(url)
            domain = parsed.netloc
            path = parsed.path
            query = parsed.query
            
            features = []
            
            # URL length features
            features.append(len(url))
            features.append(len(domain))
            features.append(len(path))
            features.append(len(query))
            features.append(0)  # fragment
            
            # Protocol
            features.append(1 if parsed.scheme == 'https' else 0)
            features.append(1 if parsed.scheme == 'http' else 0)
            features.append(1 if ':' in domain else 0)
            
            # Domain
            features.append(domain.count('.'))
            features.append(1 if domain.replace('.', '').isdigit() else 0)
            features.append(1 if '-' in domain else 0)
            
            # Composition
            features.append(url.count('/'))
            features.append(url.count('?'))
            features.append(url.count('='))
            features.append(url.count('&'))
            features.append(url.count('%'))
            features.append(url.count(';'))
            features.append(url.count(':'))
            features.append(url.count(','))
            features.append(url.count('.'))
            features.append(url.count('-'))
            features.append(url.count('_'))
            features.append(url.count('#'))
            
            # Special chars
            special_chars = set(re.findall(r'[^a-zA-Z0-9/\-._~:?#\[\]@!$&\'()*+,;=]', url))
            features.append(len(special_chars))
            features.append(sum(1 for c in url if c.isupper()))
            features.append(sum(1 for c in url if c.islower()))
            features.append(sum(1 for c in url if c.isdigit()))
            
            # Entropy
            features.append(self._calculate_entropy(url))
            features.append(self._calculate_entropy(domain))
            features.append(self._calculate_entropy(path))
            
            # IP address
            features.append(1 if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', domain) else 0)
            
            # Phishing indicators
            features.append(1 if '//' in domain else 0)
            features.append(1 if '...' in url else 0)
            features.append(1 if 'www' in domain else 0)
            features.append(1 if '.com' in path else 0)
            
            # Suspicious keywords
            keywords = ['login', 'verify', 'secure', 'account', 'update', 'confirm']
            features.append(1 if any(kw in url.lower() for kw in keywords) else 0)
            
            # Character ratios
            total = len(url)
            if total > 0:
                features.append(sum(1 for c in url if c.isalpha()) / total)
                features.append(sum(1 for c in url if c.isdigit()) / total)
                features.append(len(special_chars) / total)
            else:
                features.extend([0, 0, 0])
            
            # Pad to 87
            while len(features) < 87:
                features.append(0)
            
            return np.array(features[:87]).reshape(1, -1)
            
        except Exception as e:
            return np.zeros((1, 87))
    
    def _calculate_entropy(self, text: str) -> float:
        """Calculate Shannon entropy"""
        if not text:
            return 0.0
        
        frequencies = {}
        for char in text:
            frequencies[char] = frequencies.get(char, 0) + 1
        
        entropy = 0.0
        for freq in frequencies.values():
            p = freq / len(text)
            if p > 0:
                entropy -= p * math.log2(p)
        
        return entropy
    
    def predict_combined(self, url: str, dna_features: np.ndarray = None) -> Dict:
        """
        Combined prediction from all available models.
        
        Args:
            url: URL to analyze
            dna_features: Optional DNA feature vector
            
        Returns:
            Combined prediction with confidence
        """
        predictions = {}
        
        # Get predictions from available models
        rnn_pred = self.predict_rnn(url)
        if rnn_pred.get('available'):
            predictions['rnn'] = rnn_pred
        
        bert_pred = self.predict_url_bert(url)
        if bert_pred.get('available'):
            predictions['url_bert'] = bert_pred
        
        # DNA-based scoring (if features provided)
        if dna_features is not None:
            # Simple scoring based on DNA features
            avg_suspiciousness = np.mean(dna_features[:10])  # First 10 features
            predictions['dna'] = {
                'available': True,
                'probability': float(avg_suspiciousness),
                'prediction': 'phishing' if avg_suspiciousness > 0.5 else 'legitimate'
            }
        
        if not predictions:
            return {
                'prediction': 'unknown',
                'confidence': 0.0,
                'error': 'No models available'
            }
        
        # Combine predictions (weighted average)
        weights = {
            'rnn': 0.4,
            'url_bert': 0.4,
            'dna': 0.2
        }
        
        total_weight = 0
        weighted_prob = 0
        
        for model_name, pred in predictions.items():
            if pred.get('available'):
                weight = weights.get(model_name, 0.3)
                prob = pred.get('probability', 0.5)
                weighted_prob += prob * weight
                total_weight += weight
        
        if total_weight > 0:
            final_prob = weighted_prob / total_weight
        else:
            final_prob = 0.5
        
        return {
            'prediction': 'phishing' if final_prob > 0.5 else 'legitimate',
            'probability': final_prob,
            'confidence': abs(final_prob - 0.5) * 2,
            'model_predictions': predictions
        }
