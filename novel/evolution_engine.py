"""
Threat Evolution Engine - NOVEL CONCEPT
========================================
Tracks how phishing patterns mutate over time.
Like biological evolution, phishing techniques adapt and change.

This engine:
1. Records new phishing patterns
2. Detects emerging threats
3. Tracks pattern mutations
4. Predicts future evolution
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib


@dataclass
class PatternMutation:
    """Represents a mutation in a phishing pattern"""
    original_pattern: str
    mutated_pattern: str
    mutation_type: str  # 'character', 'structural', 'semantic'
    mutation_score: float
    timestamp: str
    first_seen: str


@dataclass
class ThreatEvolution:
    """Tracks evolution of a specific threat pattern"""
    pattern_id: str
    pattern_name: str
    first_seen: str
    last_seen: str
    mutation_count: int
    variants: List[str]
    keywords: List[str]
    risk_score: float
    active: bool = True


class ThreatEvolutionEngine:
    """
    Tracks phishing pattern evolution like biological evolution.
    
    Concepts borrowed from computational biology:
    - Patterns are like species
    - Mutations create new variants
    - Selection pressure (security measures) drives evolution
    - Fitness = ability to evade detection
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.patterns = {}  # pattern_id -> ThreatEvolution
        self.mutations = []  # List of PatternMutation
        self.timeline = defaultdict(list)  # date -> list of patterns
        
        # Load existing data
        self._load_data()
    
    def _load_data(self):
        """Load evolution data from disk"""
        patterns_path = os.path.join(self.data_dir, "evolution_patterns.json")
        if os.path.exists(patterns_path):
            with open(patterns_path, 'r') as f:
                data = json.load(f)
                for p in data:
                    self.patterns[p['pattern_id']] = ThreatEvolution(**p)
            print(f"Loaded {len(self.patterns)} evolution patterns")
    
    def _save_data(self):
        """Save evolution data to disk"""
        patterns_path = os.path.join(self.data_dir, "evolution_patterns.json")
        os.makedirs(os.path.dirname(patterns_path), exist_ok=True)
        
        data = [
            {
                'pattern_id': p.pattern_id,
                'pattern_name': p.pattern_name,
                'first_seen': p.first_seen,
                'last_seen': p.last_seen,
                'mutation_count': p.mutation_count,
                'variants': p.variants,
                'keywords': p.keywords,
                'risk_score': p.risk_score,
                'active': p.active
            }
            for p in self.patterns.values()
        ]
        
        with open(patterns_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _generate_pattern_id(self, url: str) -> str:
        """Generate unique ID for a URL pattern"""
        # Normalize URL for pattern matching
        normalized = url.lower()
        normalized = normalized.replace('http://', '').replace('https://', '')
        normalized = normalized.replace('www.', '')
        
        # Create hash
        return hashlib.md5(normalized.encode()).hexdigest()[:12]
    
    def track_pattern(self, url: str, metadata: Dict = None):
        """
        Record a new phishing pattern.
        
        Args:
            url: The phishing URL
            metadata: Additional metadata about the URL
        """
        pattern_id = self._generate_pattern_id(url)
        now = datetime.now().isoformat()
        
        if pattern_id in self.patterns:
            # Update existing pattern
            pattern = self.patterns[pattern_id]
            pattern.last_seen = now
            pattern.mutation_count += 1
            
            # Check if this is a new variant
            if url not in pattern.variants:
                pattern.variants.append(url)
                self._detect_mutation(pattern, url)
        else:
            # Create new pattern
            keywords = self._extract_keywords(url)
            
            pattern = ThreatEvolution(
                pattern_id=pattern_id,
                pattern_name=self._generate_pattern_name(url),
                first_seen=now,
                last_seen=now,
                mutation_count=1,
                variants=[url],
                keywords=keywords,
                risk_score=self._calculate_risk_score(url)
            )
            
            self.patterns[pattern_id] = pattern
        
        # Add to timeline
        date_key = datetime.now().strftime('%Y-%m-%d')
        self.timeline[date_key].append(pattern_id)
        
        # Save
        self._save_data()
        
        return pattern_id
    
    def _extract_keywords(self, url: str) -> List[str]:
        """Extract meaningful keywords from URL"""
        keywords = []
        
        # Common phishing keywords
        phishing_keywords = [
            'login', 'verify', 'secure', 'account', 'update', 'confirm',
            'password', 'credential', 'signin', 'auth', 'banking',
            'paypal', 'apple', 'microsoft', 'google', 'amazon', 'netflix',
            'facebook', 'security', 'alert', 'warning', 'suspended'
        ]
        
        url_lower = url.lower()
        for keyword in phishing_keywords:
            if keyword in url_lower:
                keywords.append(keyword)
        
        # Extract domain parts
        from urllib.parse import urlparse
        parsed = urlparse(url)
        if parsed.netloc:
            parts = parsed.netloc.split('.')
            keywords.extend([p for p in parts if len(p) > 3])
        
        return list(set(keywords))
    
    def _generate_pattern_name(self, url: str) -> str:
        """Generate a human-readable pattern name"""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        
        # Get domain
        domain = parsed.netloc.split('.')[0] if parsed.netloc else 'unknown'
        
        # Get main path
        path_parts = [p for p in parsed.path.split('/') if p]
        main_path = path_parts[0] if path_parts else ''
        
        return f"{domain}_{main_path}_pattern"
    
    def _calculate_risk_score(self, url: str) -> float:
        """Calculate risk score for a URL"""
        score = 0.5  # Base score
        
        # IP address in domain
        import re
        if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url):
            score += 0.3
        
        # Suspicious keywords
        suspicious = ['login', 'verify', 'secure', 'account', 'update']
        for keyword in suspicious:
            if keyword in url.lower():
                score += 0.05
        
        # Long URL
        if len(url) > 100:
            score += 0.1
        
        return min(1.0, score)
    
    def _detect_mutation(self, pattern: ThreatEvolution, new_url: str):
        """Detect what type of mutation occurred"""
        for variant in pattern.variants[-1:]:  # Compare with last variant
            mutation_type = self._classify_mutation(variant, new_url)
            
            mutation = PatternMutation(
                original_pattern=variant,
                mutated_pattern=new_url,
                mutation_type=mutation_type,
                mutation_score=self._calculate_mutation_score(variant, new_url),
                timestamp=datetime.now().isoformat(),
                first_seen=pattern.first_seen
            )
            
            self.mutations.append(mutation)
    
    def _classify_mutation(self, original: str, mutated: str) -> str:
        """Classify the type of mutation"""
        # Simple heuristics
        if len(abs(len(original) - len(mutated))) > 20:
            return 'structural'
        
        # Check for character changes
        orig_chars = set(original)
        mut_chars = set(mutated)
        
        if len(orig_chars.symmetric_difference(mut_chars)) > 5:
            return 'character'
        
        return 'semantic'
    
    def _calculate_mutation_score(self, original: str, mutated: str) -> float:
        """Calculate how different two URLs are"""
        if not original or not mutated:
            return 0.0
        
        # Simple Levenshtein-like distance
        max_len = max(len(original), len(mutated))
        if max_len == 0:
            return 0.0
        
        matches = sum(1 for a, b in zip(original, mutated) if a == b)
        return 1.0 - (matches / max_len)
    
    def detect_emerging_threats(self, window_days: int = 7) -> List[Dict]:
        """
        Identify new patterns that appeared recently.
        
        Args:
            window_days: Look back this many days
            
        Returns:
            List of emerging threats
        """
        cutoff_date = (datetime.now() - timedelta(days=window_days)).strftime('%Y-%m-%d')
        
        emerging = []
        for pattern in self.patterns.values():
            if pattern.first_seen >= cutoff_date:
                emerging.append({
                    'pattern_id': pattern.pattern_id,
                    'pattern_name': pattern.pattern_name,
                    'first_seen': pattern.first_seen,
                    'variant_count': len(pattern.variants),
                    'risk_score': pattern.risk_score,
                    'keywords': pattern.keywords
                })
        
        return sorted(emerging, key=lambda x: x['risk_score'], reverse=True)
    
    def predict_next_mutation(self, pattern_id: str) -> List[Dict]:
        """
        Predict how a pattern might evolve next.
        
        Uses historical mutation patterns to predict future variants.
        
        Args:
            pattern_id: ID of the pattern to predict
            
        Returns:
            List of predicted mutations
        """
        if pattern_id not in self.patterns:
            return []
        
        pattern = self.patterns[pattern_id]
        
        # Analyze past mutations
        past_mutations = [m for m in self.mutations 
                         if m.original_pattern in pattern.variants]
        
        predictions = []
        
        # Predict based on mutation history
        if past_mutations:
            # Most common mutation type
            mutation_types = [m.mutation_type for m in past_mutations]
            most_common = max(set(mutation_types), key=mutation_types.count)
            
            predictions.append({
                'prediction_type': most_common,
                'confidence': mutation_types.count(most_common) / len(mutation_types),
                'description': f"Pattern likely to continue {most_common} mutations"
            })
        
        # Predict based on keywords
        if pattern.keywords:
            predictions.append({
                'prediction_type': 'keyword_expansion',
                'confidence': 0.7,
                'keywords': pattern.keywords,
                'description': f"May expand to include related keywords: {pattern.keywords}"
            })
        
        return predictions
    
    def get_evolution_report(self) -> Dict:
        """
        Generate comprehensive report on threat evolution.
        
        Returns:
            Dictionary with evolution statistics and trends
        """
        total_patterns = len(self.patterns)
        total_mutations = len(self.mutations)
        
        # Active vs inactive
        active_patterns = sum(1 for p in self.patterns.values() if p.active)
        
        # Risk distribution
        high_risk = sum(1 for p in self.patterns.values() if p.risk_score > 0.7)
        medium_risk = sum(1 for p in self.patterns.values() if 0.4 <= p.risk_score <= 0.7)
        low_risk = sum(1 for p in self.patterns.values() if p.risk_score < 0.4)
        
        # Top keywords
        all_keywords = []
        for p in self.patterns.values():
            all_keywords.extend(p.keywords)
        
        keyword_counts = defaultdict(int)
        for kw in all_keywords:
            keyword_counts[kw] += 1
        
        top_keywords = sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        
        # Timeline analysis
        recent_patterns = self.detect_emerging_threats(window_days=30)
        
        return {
            'summary': {
                'total_patterns': total_patterns,
                'total_mutations': total_mutations,
                'active_patterns': active_patterns,
                'inactive_patterns': total_patterns - active_patterns
            },
            'risk_distribution': {
                'high_risk': high_risk,
                'medium_risk': medium_risk,
                'low_risk': low_risk
            },
            'top_keywords': top_keywords,
            'recent_emerging_threats': recent_patterns[:10],
            'mutation_statistics': {
                'total_mutations': total_mutations,
                'avg_mutations_per_pattern': total_mutations / max(total_patterns, 1)
            }
        }
    
    def get_pattern_history(self, pattern_id: str) -> Dict:
        """Get complete history of a pattern"""
        if pattern_id not in self.patterns:
            return {}
        
        pattern = self.patterns[pattern_id]
        
        # Get mutations for this pattern
        pattern_mutations = [
            {
                'original': m.original_pattern,
                'mutated': m.mutated_pattern,
                'type': m.mutation_type,
                'score': m.mutation_score,
                'timestamp': m.timestamp
            }
            for m in self.mutations
            if m.original_pattern in pattern.variants or m.mutated_pattern in pattern.variants
        ]
        
        return {
            'pattern': {
                'id': pattern.pattern_id,
                'name': pattern.pattern_name,
                'first_seen': pattern.first_seen,
                'last_seen': pattern.last_seen,
                'risk_score': pattern.risk_score,
                'keywords': pattern.keywords
            },
            'variants': pattern.variants,
            'mutations': pattern_mutations,
            'mutation_count': pattern.mutation_count
        }
    
    def visualize_evolution(self) -> str:
        """
        Generate ASCII visualization of evolution timeline.
        
        Returns:
            ASCII art showing evolution timeline
        """
        if not self.timeline:
            return "No evolution data available"
        
        # Get date range
        dates = sorted(self.timeline.keys())
        if not dates:
            return "No dates available"
        
        # Create simple ASCII chart
        lines = []
        lines.append("=" * 60)
        lines.append("THREAT EVOLUTION TIMELINE")
        lines.append("=" * 60)
        
        for date in dates[-14:]:  # Last 14 days
            count = len(self.timeline[date])
            bar = "█" * min(count, 50)
            lines.append(f"{date}: {bar} ({count})")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)
