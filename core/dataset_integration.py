"""
PhishGuard AI - Dataset Integration
====================================
Uses the 11,430 URL dataset for pattern matching.
Extracts known phishing/legitimate URL patterns.
"""

import os
import re
import pandas as pd
from typing import Dict, List, Set, Tuple
from urllib.parse import urlparse


class DatasetAnalyzer:
    """
    Analyzes the phishing dataset to extract patterns.
    Uses 87 features for accurate classification.
    """
    
    def __init__(self):
        self.dataset_path = os.path.join('data', 'dataset_phishing.csv')
        self.phishing_patterns: Set[str] = set()
        self.legitimate_patterns: Set[str] = set()
        self.phishing_tlds: Dict[str, int] = {}
        self.legitimate_tlds: Dict[str, int] = {}
        self.phishing_keywords: Dict[str, int] = {}
        self.legitimate_keywords: Dict[str, int] = {}
        self.avg_features: Dict[str, Dict[str, float]] = {}
        
        self._load_dataset()
    
    def _load_dataset(self):
        """Load and analyze the dataset"""
        if not os.path.exists(self.dataset_path):
            print(f"Dataset not found at {self.dataset_path}")
            return
        
        try:
            df = pd.read_csv(self.dataset_path)
            
            # Separate phishing and legitimate
            phishing_df = df[df['status'] == 'phishing']
            legitimate_df = df[df['status'] == 'legitimate']
            
            # Extract TLD patterns
            self._extract_tld_patterns(phishing_df, legitimate_df)
            
            # Extract keyword patterns
            self._extract_keyword_patterns(phishing_df, legitimate_df)
            
            # Calculate average features
            self._calculate_average_features(phishing_df, legitimate_df)
            
            # Extract URL patterns
            self._extract_url_patterns(phishing_df, legitimate_df)
            
            print(f"Dataset loaded: {len(phishing_df)} phishing, {len(legitimate_df)} legitimate URLs")
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
    
    def _extract_tld_patterns(self, phishing_df: pd.DataFrame, legitimate_df: pd.DataFrame):
        """Extract TLD patterns from dataset"""
        # Phishing TLDs
        for url in phishing_df['url']:
            try:
                parsed = urlparse(url)
                tld = parsed.netloc.split('.')[-1].lower()
                self.phishing_tlds[tld] = self.phishing_tlds.get(tld, 0) + 1
            except:
                pass
        
        # Legitimate TLDs
        for url in legitimate_df['url']:
            try:
                parsed = urlparse(url)
                tld = parsed.netloc.split('.')[-1].lower()
                self.legitimate_tlds[tld] = self.legitimate_tlds.get(tld, 0) + 1
            except:
                pass
    
    def _extract_keyword_patterns(self, phishing_df: pd.DataFrame, legitimate_df: pd.DataFrame):
        """Extract keyword patterns from dataset"""
        # Common phishing keywords
        phishing_keywords = [
            'login', 'verify', 'secure', 'account', 'update', 'confirm',
            'password', 'credential', 'signin', 'auth', 'banking',
            'paypal', 'apple', 'microsoft', 'amazon', 'netflix',
            'facebook', 'security', 'alert', 'warning', 'suspended',
            'unusual', 'activity', 'restricted', 'limited', 'urgent'
        ]
        
        # Count in phishing URLs
        for url in phishing_df['url']:
            url_lower = url.lower()
            for kw in phishing_keywords:
                if kw in url_lower:
                    self.phishing_keywords[kw] = self.phishing_keywords.get(kw, 0) + 1
        
        # Count in legitimate URLs
        for url in legitimate_df['url']:
            url_lower = url.lower()
            for kw in phishing_keywords:
                if kw in url_lower:
                    self.legitimate_keywords[kw] = self.legitimate_keywords.get(kw, 0) + 1
    
    def _calculate_average_features(self, phishing_df: pd.DataFrame, legitimate_df: pd.DataFrame):
        """Calculate average feature values"""
        numeric_cols = phishing_df.select_dtypes(include=['int64', 'float64']).columns
        
        phishing_avgs = {}
        legitimate_avgs = {}
        
        for col in numeric_cols:
            if col != 'status':
                phishing_avgs[col] = phishing_df[col].mean()
                legitimate_avgs[col] = legitimate_df[col].mean()
        
        self.avg_features = {
            'phishing': phishing_avgs,
            'legitimate': legitimate_avgs
        }
    
    def _extract_url_patterns(self, phishing_df: pd.DataFrame, legitimate_df: pd.DataFrame):
        """Extract URL structural patterns"""
        # Phishing patterns
        for url in phishing_df['url']:
            parsed = urlparse(url)
            
            # Store domain patterns
            domain = parsed.netloc.lower()
            if '.' in domain:
                parts = domain.split('.')
                if len(parts) > 2:
                    self.phishing_patterns.add(f"subdomain:{parts[0]}")
            
            # Store path patterns
            if parsed.path:
                path_parts = parsed.path.split('/')
                for part in path_parts:
                    if part and len(part) > 3:
                        self.phishing_patterns.add(f"path:{part}")
        
        # Legitimate patterns
        for url in legitimate_df['url']:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            
            # Store domain patterns
            if '.' in domain:
                parts = domain.split('.')
                if len(parts) >= 2:
                    self.legitimate_patterns.add(f"domain:{parts[-2]}.{parts[-1]}")
    
    def get_tld_risk(self, tld: str) -> float:
        """Get risk score for a TLD based on dataset"""
        tld = tld.lower()
        
        phishing_count = self.phishing_tlds.get(tld, 0)
        legitimate_count = self.legitimate_tlds.get(tld, 0)
        
        total = phishing_count + legitimate_count
        if total == 0:
            return 0.5  # Unknown TLD
        
        # Risk is proportion of phishing
        return phishing_count / total
    
    def get_keyword_risk(self, url: str) -> float:
        """Get risk score based on keywords in URL"""
        url_lower = url.lower()
        
        phishing_score = 0
        legitimate_score = 0
        
        for kw, count in self.phishing_keywords.items():
            if kw in url_lower:
                phishing_score += count
        
        for kw, count in self.legitimate_keywords.items():
            if kw in url_lower:
                legitimate_score += count
        
        total = phishing_score + legitimate_score
        if total == 0:
            return 0.5
        
        return phishing_score / total
    
    def get_feature_comparison(self, url_features: Dict[str, float]) -> Dict:
        """Compare URL features against dataset averages"""
        comparison = {
            'phishing_similarity': 0.0,
            'legitimate_similarity': 0.0,
            'closer_to': 'unknown'
        }
        
        if not self.avg_features:
            return comparison
        
        phishing_avgs = self.avg_features.get('phishing', {})
        legitimate_avgs = self.avg_features.get('legitimate', {})
        
        # Calculate distance to phishing average
        phishing_distance = 0
        legitimate_distance = 0
        feature_count = 0
        
        for feature, value in url_features.items():
            if feature in phishing_avgs and feature in legitimate_avgs:
                phishing_distance += abs(value - phishing_avgs[feature])
                legitimate_distance += abs(value - legitimate_avgs[feature])
                feature_count += 1
        
        if feature_count > 0:
            phishing_distance /= feature_count
            legitimate_distance /= feature_count
            
            # Convert to similarity (lower distance = higher similarity)
            total = phishing_distance + legitimate_distance
            if total > 0:
                comparison['phishing_similarity'] = 1.0 - (phishing_distance / total)
                comparison['legitimate_similarity'] = 1.0 - (legitimate_distance / total)
                
                if comparison['phishing_similarity'] > comparison['legitimate_similarity']:
                    comparison['closer_to'] = 'phishing'
                else:
                    comparison['closer_to'] = 'legitimate'
        
        return comparison
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        return {
            'total_urls': len(self.phishing_patterns) + len(self.legitimate_patterns),
            'phishing_tlds': len(self.phishing_tlds),
            'legitimate_tlds': len(self.legitimate_tlds),
            'phishing_keywords': len(self.phishing_keywords),
            'legitimate_keywords': len(self.legitimate_keywords),
            'avg_features': self.avg_features
        }


# Global instance
dataset_analyzer = DatasetAnalyzer()
