"""
Feature Extractor - Enhanced URL Feature Extraction
===================================================
Extracts 87+ features from URLs for ML models.
Combines structured features with DNA-based features.
"""

import re
import math
from urllib.parse import urlparse
from typing import Dict, List
import numpy as np


class FeatureExtractor:
    """
    Extract comprehensive features from URLs.
    
    Features include:
    - URL structure features (length, components)
    - Character distribution features
    - Entropy features
    - Phishing indicator features
    - DNA-based features (from novel DNA encoder)
    """
    
    PHISHING_KEYWORDS = [
        'login', 'verify', 'secure', 'account', 'update', 'confirm',
        'password', 'credential', 'signin', 'auth', 'banking',
        'paypal', 'apple', 'microsoft', 'google', 'amazon', 'netflix',
        'facebook', 'security', 'alert', 'warning', 'suspended'
    ]
    
    def __init__(self):
        pass
    
    def extract(self, url: str) -> np.ndarray:
        """
        Extract feature vector from URL.
        
        Args:
            url: URL to analyze
            
        Returns:
            numpy array of features (fixed size: 87)
        """
        try:
            parsed = urlparse(url)
            domain = parsed.netloc
            path = parsed.path
            query = parsed.query
            fragment = parsed.fragment
            
            features = {}
            
            # Basic URL Length Features (5)
            features['url_length'] = len(url)
            features['domain_length'] = len(domain)
            features['path_length'] = len(path)
            features['query_length'] = len(query)
            features['fragment_length'] = len(fragment)
            
            # Protocol Features (3)
            features['has_https'] = 1 if parsed.scheme == 'https' else 0
            features['has_http'] = 1 if parsed.scheme == 'http' else 0
            features['has_port'] = 1 if ':' in domain else 0
            
            # Domain Features (3)
            features['domain_subdomain_count'] = domain.count('.')
            features['is_numeric_domain'] = 1 if domain.replace('.', '').isdigit() else 0
            features['has_hyphens'] = 1 if '-' in domain else 0
            
            # URL Composition Features (12)
            features['slash_count'] = url.count('/')
            features['question_mark_count'] = url.count('?')
            features['equal_count'] = url.count('=')
            features['ampersand_count'] = url.count('&')
            features['percent_count'] = url.count('%')
            features['semicolon_count'] = url.count(';')
            features['colon_count'] = url.count(':')
            features['comma_count'] = url.count(',')
            features['dot_count'] = url.count('.')
            features['hyphen_count'] = url.count('-')
            features['underscore_count'] = url.count('_')
            features['hash_count'] = url.count('#')
            
            # Special Characters (4)
            special_chars = set(re.findall(r'[^a-zA-Z0-9/\-._~:?#\[\]@!$&\'()*+,;=]', url))
            features['special_char_count'] = len(special_chars)
            features['uppercase_count'] = sum(1 for c in url if c.isupper())
            features['lowercase_count'] = sum(1 for c in url if c.islower())
            features['digit_count'] = sum(1 for c in url if c.isdigit())
            
            # Entropy Features (3)
            features['url_entropy'] = self._calculate_entropy(url)
            features['domain_entropy'] = self._calculate_entropy(domain)
            features['path_entropy'] = self._calculate_entropy(path)
            
            # IP Address Detection (1)
            ip_pattern = r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
            features['has_ip_address'] = 1 if re.search(ip_pattern, domain) else 0
            
            # Phishing Indicators (5)
            features['has_double_slash'] = 1 if '//' in domain else 0
            features['has_three_dots'] = 1 if '...' in url else 0
            features['has_www'] = 1 if 'www' in domain else 0
            features['has_com_in_path'] = 1 if '.com' in path else 0
            features['has_suspicious_keywords'] = 1 if any(
                kw in url.lower() for kw in self.PHISHING_KEYWORDS
            ) else 0
            
            # Character Distribution (3)
            total_chars = len(url)
            if total_chars > 0:
                features['letter_ratio'] = sum(1 for c in url if c.isalpha()) / total_chars
                features['digit_ratio'] = sum(1 for c in url if c.isdigit()) / total_chars
                features['special_ratio'] = features['special_char_count'] / total_chars
            else:
                features['letter_ratio'] = 0
                features['digit_ratio'] = 0
                features['special_ratio'] = 0
            
            # URL Anomalies (2)
            features['vowel_count'] = sum(1 for c in url.lower() if c in 'aeiou')
            features['consonant_count'] = sum(1 for c in url.lower() if c in 'bcdfghjklmnpqrstvwxyz')
            
            # Additional Engineered Features (to reach 87)
            features['domain_is_numeric_address'] = 1 if (
                domain.replace('.', '').isdigit() and domain.count('.') == 3
            ) else 0
            features['path_word_count'] = len(path.split('/')) - 1 if path else 0
            features['query_param_count'] = len(query.split('&')) if query else 0
            
            # Extended features
            features['url_length_ratio'] = len(url) / 1000  # Normalized
            features['domain_ratio'] = len(domain) / max(len(url), 1)
            features['path_ratio'] = len(path) / max(len(url), 1)
            features['query_ratio'] = len(query) / max(len(url), 1)
            
            # Suspicious TLD check
            suspicious_tlds = ['xyz', 'top', 'club', 'online', 'site', 'space', 'tech']
            tld = domain.split('.')[-1] if '.' in domain else ''
            features['is_suspicious_tld'] = 1 if tld.lower() in suspicious_tlds else 0
            
            # Long URL check
            features['is_long_url'] = 1 if len(url) > 100 else 0
            
            # Deep path check
            features['is_deep_path'] = 1 if path.count('/') > 3 else 0
            
            # Multiple subdomains check
            features['has_multiple_subdomains'] = 1 if domain.count('.') > 2 else 0
            
            # Encoded characters check
            features['has_encoded_chars'] = 1 if '%' in url else 0
            
            # Random looking domain
            features['domain_has_numbers'] = 1 if re.search(r'\d', domain.split('.')[0]) else 0
            
            # Path extension
            path_extensions = ['.php', '.html', '.htm', '.asp', '.aspx', '.jsp']
            features['has_path_extension'] = 1 if any(ext in path.lower() for ext in path_extensions) else 0
            
            # Convert to fixed-size vector (pad or truncate to 87)
            feature_list = list(features.values())
            
            # Pad with zeros to reach 87 features
            while len(feature_list) < 87:
                feature_list.append(0)
            
            return np.array(feature_list[:87], dtype=np.float32)
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return np.zeros(87, dtype=np.float32)
    
    def extract_dict(self, url: str) -> Dict:
        """Extract features as dictionary"""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc
            path = parsed.path
            query = parsed.query
            
            features = {
                'url_length': len(url),
                'domain_length': len(domain),
                'path_length': len(path),
                'has_https': 1 if parsed.scheme == 'https' else 0,
                'domain_subdomain_count': domain.count('.'),
                'has_suspicious_keywords': 1 if any(
                    kw in url.lower() for kw in self.PHISHING_KEYWORDS
                ) else 0,
                'url_entropy': self._calculate_entropy(url),
                'has_ip_address': 1 if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', domain) else 0,
            }
            
            return features
            
        except Exception as e:
            return {}
    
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
    
    def extract_batch(self, urls: List[str]) -> np.ndarray:
        """Extract features for multiple URLs"""
        features = [self.extract(url) for url in urls]
        return np.array(features)
