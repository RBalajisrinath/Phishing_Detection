"""
PhishRAG: Multi-Modal RAG System for Phishing Detection
=========================================================
Retrieves from multiple knowledge sources:
1. DNA Pattern Store - Similar phishing URL patterns
2. Threat Intelligence Store - Known threat campaigns
3. Evolution Pattern Store - How threats evolve

Uses local LLM via Ollama for explanations.
"""

import json
import os
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


@dataclass
class ThreatIntelligence:
    """Represents a threat intelligence entry"""
    url: str
    threat_type: str
    campaign: str
    first_seen: str
    last_seen: str
    origin: str
    description: str
    risk_score: float
    tags: List[str] = field(default_factory=list)


@dataclass
class RAGResult:
    """Result from RAG retrieval"""
    query: str
    similar_patterns: List[Dict]
    threat_intel: List[ThreatIntelligence]
    evolution_context: List[Dict]
    combined_context: str
    confidence_score: float


class PhishRAG:
    """
    Multi-modal RAG system for phishing detection.
    
    Retrieves from three knowledge sources:
    1. DNA patterns - Similar URL structures
    2. Threat intelligence - Known campaigns
    3. Evolution patterns - How threats mutate
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        ollama_model: str = "llama3.2:1b",
        data_dir: str = "data"
    ):
        self.data_dir = data_dir
        self.ollama_model = ollama_model
        self.ollama_url = "http://localhost:11434/api/generate"
        
        # Initialize embedding model
        if HAS_SENTENCE_TRANSFORMERS:
            print(f"Loading embedding model: {embedding_model}")
            self.embedder = SentenceTransformer(embedding_model)
        else:
            print("Warning: sentence-transformers not installed. Using fallback embeddings.")
            self.embedder = None
        
        # Knowledge stores
        self.dna_patterns = []  # DNA pattern store
        self.threat_intel = []  # Threat intelligence store
        self.evolution_patterns = []  # Evolution pattern store
        
        # FAISS indices
        self.dna_index = None
        self.threat_index = None
        
        # Load existing data
        self._load_data()
    
    def _load_data(self):
        """Load existing knowledge bases"""
        # Load DNA patterns
        dna_path = os.path.join(self.data_dir, "dna_patterns", "patterns.json")
        if os.path.exists(dna_path):
            with open(dna_path, 'r') as f:
                self.dna_patterns = json.load(f)
            print(f"Loaded {len(self.dna_patterns)} DNA patterns")
        
        # Load threat intelligence
        threat_path = os.path.join(self.data_dir, "threat_intel", "threats.json")
        if os.path.exists(threat_path):
            with open(threat_path, 'r') as f:
                self.threat_intel = json.load(f)
            print(f"Loaded {len(self.threat_intel)} threat intel entries")
        
        # Load evolution patterns
        evolution_path = os.path.join(self.data_dir, "evolution_patterns.json")
        if os.path.exists(evolution_path):
            with open(evolution_path, 'r') as f:
                self.evolution_patterns = json.load(f)
            print(f"Loaded {len(self.evolution_patterns)} evolution patterns")
        
        # Build indices if data exists
        if self.dna_patterns:
            self._build_dna_index()
        if self.threat_intel:
            self._build_threat_index()
    
    def _build_dna_index(self):
        """Build FAISS index for DNA patterns"""
        if not HAS_FAISS or not self.embedder:
            return
        
        print("Building DNA pattern index...")
        
        # Create embeddings for all DNA patterns
        texts = [p.get('url', '') for p in self.dna_patterns]
        embeddings = self.embedder.encode(texts, show_progress_bar=False)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.dna_index = faiss.IndexFlatL2(dimension)
        self.dna_index.add(embeddings.astype('float32'))
        
        print(f"DNA index built with {self.dna_index.ntotal} entries")
    
    def _build_threat_index(self):
        """Build FAISS index for threat intelligence"""
        if not HAS_FAISS or not self.embedder:
            return
        
        print("Building threat intelligence index...")
        
        # Create embeddings for threat descriptions
        texts = [t.get('description', '') for t in self.threat_intel]
        embeddings = self.embedder.encode(texts, show_progress_bar=False)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.threat_index = faiss.IndexFlatL2(dimension)
        self.threat_index.add(embeddings.astype('float32'))
        
        print(f"Threat index built with {self.threat_index.ntotal} entries")
    
    def add_dna_pattern(self, pattern: Dict):
        """Add a new DNA pattern to the knowledge base"""
        self.dna_patterns.append(pattern)
        
        # Update index if available
        if self.embedder and HAS_FAISS:
            embedding = self.embedder.encode([pattern.get('url', '')])
            if self.dna_index is None:
                dimension = embedding.shape[1]
                self.dna_index = faiss.IndexFlatL2(dimension)
            self.dna_index.add(embedding.astype('float32'))
        
        # Save to disk
        self._save_dna_patterns()
    
    def add_threat_intel(self, threat: ThreatIntelligence):
        """Add new threat intelligence"""
        self.threat_intel.append(threat.__dict__)
        
        # Update index if available
        if self.embedder and HAS_FAISS:
            embedding = self.embedder.encode([threat.description])
            if self.threat_index is None:
                dimension = embedding.shape[1]
                self.threat_index = faiss.IndexFlatL2(dimension)
            self.threat_index.add(embedding.astype('float32'))
        
        # Save to disk
        self._save_threat_intel()
    
    def add_evolution_pattern(self, pattern: Dict):
        """Add an evolution pattern (how threats mutate)"""
        pattern['timestamp'] = datetime.now().isoformat()
        self.evolution_patterns.append(pattern)
        self._save_evolution_patterns()
    
    def _save_dna_patterns(self):
        """Save DNA patterns to disk"""
        path = os.path.join(self.data_dir, "dna_patterns", "patterns.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.dna_patterns, f, indent=2)
    
    def _save_threat_intel(self):
        """Save threat intelligence to disk"""
        path = os.path.join(self.data_dir, "threat_intel", "threats.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.threat_intel, f, indent=2)
    
    def _save_evolution_patterns(self):
        """Save evolution patterns to disk"""
        path = os.path.join(self.data_dir, "evolution_patterns.json")
        with open(path, 'w') as f:
            json.dump(self.evolution_patterns, f, indent=2)
    
    def retrieve_similar_dna(self, url: str, k: int = 5) -> List[Dict]:
        """Retrieve similar DNA patterns from knowledge base"""
        if not self.dna_index or not self.embedder or self.dna_index.ntotal == 0:
            # Fallback: return most recent patterns
            return self.dna_patterns[:k]
        
        # Encode query
        query_embedding = self.embedder.encode([url])
        
        # Search
        distances, indices = self.dna_index.search(query_embedding.astype('float32'), k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.dna_patterns):
                result = self.dna_patterns[idx].copy()
                result['similarity_score'] = float(1 / (1 + distance))
                results.append(result)
        
        return results
    
    def retrieve_threat_intel(self, query: str, k: int = 3) -> List[ThreatIntelligence]:
        """Retrieve relevant threat intelligence"""
        if not self.threat_index or not self.embedder or self.threat_index.ntotal == 0:
            # Fallback: return most recent threats
            return [ThreatIntelligence(**t) for t in self.threat_intel[:k]]
        
        # Encode query
        query_embedding = self.embedder.encode([query])
        
        # Search
        distances, indices = self.threat_index.search(query_embedding.astype('float32'), k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.threat_intel):
                threat = self.threat_intel[idx].copy()
                threat['relevance_score'] = float(1 / (1 + distance))
                results.append(ThreatIntelligence(**threat))
        
        return results
    
    def retrieve_evolution_context(self, url: str) -> List[Dict]:
        """Retrieve evolution context for a URL pattern"""
        # Simple keyword-based retrieval for evolution patterns
        url_lower = url.lower()
        
        relevant = []
        for pattern in self.evolution_patterns:
            keywords = pattern.get('keywords', [])
            if any(kw.lower() in url_lower for kw in keywords):
                relevant.append(pattern)
        
        return relevant[-5:]  # Return last 5 relevant patterns
    
    def analyze_with_llm(self, context: str, url: str) -> str:
        """
        Use local LLM via Ollama to analyze the URL.
        
        Args:
            context: Retrieved context from RAG
            url: URL to analyze
            
        Returns:
            LLM-generated analysis
        """
        if not HAS_REQUESTS:
            return "LLM analysis not available (requests library not installed)"
        
        prompt = f"""You are a cybersecurity expert analyzing a potentially phishing URL.

ANALYSIS CONTEXT:
{context}

URL TO ANALYZE:
{url}

Based on the retrieved context and URL analysis, provide:
1. Threat Assessment (Phishing/Legitimate/Suspicious)
2. Key Risk Factors (list the suspicious elements)
3. Similar Known Threats (if any matches found)
4. Recommended Action
5. Confidence Level (Low/Medium/High)

Provide a concise, professional analysis."""
        
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json().get('response', 'No response from LLM')
            else:
                return f"LLM request failed: {response.status_code}"
                
        except Exception as e:
            return f"LLM analysis error: {str(e)}"
    
    def analyze_url(self, url: str, dna_sequence=None) -> RAGResult:
        """
        Full RAG-powered analysis of a URL.
        
        Args:
            url: URL to analyze
            dna_sequence: Optional pre-computed DNA sequence
            
        Returns:
            RAGResult with all retrieved context
        """
        print(f"Analyzing URL: {url}")
        
        # 1. Retrieve similar DNA patterns
        similar_patterns = self.retrieve_similar_dna(url, k=5)
        print(f"Found {len(similar_patterns)} similar patterns")
        
        # 2. Retrieve threat intelligence
        threat_intel = self.retrieve_threat_intel(url, k=3)
        print(f"Found {len(threat_intel)} threat intel entries")
        
        # 3. Retrieve evolution context
        evolution_context = self.retrieve_evolution_context(url)
        print(f"Found {len(evolution_context)} evolution patterns")
        
        # 4. Combine context
        combined_context = self._combine_context(
            url, similar_patterns, threat_intel, evolution_context, dna_sequence
        )
        
        # 5. Calculate confidence score
        confidence_score = self._calculate_confidence(
            similar_patterns, threat_intel, evolution_context
        )
        
        # 6. Generate LLM analysis
        llm_analysis = self.analyze_with_llm(combined_context, url)
        
        return RAGResult(
            query=url,
            similar_patterns=similar_patterns,
            threat_intel=threat_intel,
            evolution_context=evolution_context,
            combined_context=combined_context + "\n\nLLM ANALYSIS:\n" + llm_analysis,
            confidence_score=confidence_score
        )
    
    def _combine_context(
        self,
        url: str,
        similar_patterns: List[Dict],
        threat_intel: List[ThreatIntelligence],
        evolution_context: List[Dict],
        dna_sequence=None
    ) -> str:
        """Combine all retrieved context into a single string"""
        context_parts = []
        
        context_parts.append(f"URL: {url}")
        context_parts.append(f"Analysis Time: {datetime.now().isoformat()}")
        
        # DNA analysis
        if dna_sequence:
            context_parts.append(f"\nDNA ANALYSIS:")
            context_parts.append(f"- Mutation Score: {dna_sequence.mutation_score:.4f}")
            context_parts.append(f"- Gene Count: {dna_sequence.gene_count}")
            context_parts.append(f"- Suspicious Genes: {len(dna_sequence.suspicious_genes)}")
            context_parts.append(f"- Entropy Profile: {dna_sequence.entropy_profile:.4f}")
        
        # Similar patterns
        if similar_patterns:
            context_parts.append(f"\nSIMILAR KNOWN PHISHING PATTERNS ({len(similar_patterns)} found):")
            for i, pattern in enumerate(similar_patterns[:3], 1):
                similarity = pattern.get('similarity_score', 0)
                context_parts.append(f"  {i}. {pattern.get('url', 'N/A')} (similarity: {similarity:.2%})")
        
        # Threat intelligence
        if threat_intel:
            context_parts.append(f"\nTHREAT INTELLIGENCE ({len(threat_intel)} entries):")
            for threat in threat_intel[:3]:
                context_parts.append(f"  - Campaign: {threat.campaign}")
                context_parts.append(f"    Type: {threat.threat_type}")
                context_parts.append(f"    Origin: {threat.origin}")
                context_parts.append(f"    Risk Score: {threat.risk_score}")
        
        # Evolution context
        if evolution_context:
            context_parts.append(f"\nEVOLUTION CONTEXT ({len(evolution_context)} patterns):")
            for pattern in evolution_context[-3:]:
                context_parts.append(f"  - Pattern: {pattern.get('pattern', 'N/A')}")
                context_parts.append(f"    First Seen: {pattern.get('first_seen', 'N/A')}")
                context_parts.append(f"    Mutations: {pattern.get('mutation_count', 0)}")
        
        return "\n".join(context_parts)
    
    def _calculate_confidence(
        self,
        similar_patterns: List[Dict],
        threat_intel: List[ThreatIntelligence],
        evolution_context: List[Dict]
    ) -> float:
        """Calculate confidence score based on retrieved evidence"""
        score = 0.0
        
        # Similar patterns boost confidence
        if similar_patterns:
            max_similarity = max(p.get('similarity_score', 0) for p in similar_patterns)
            score += max_similarity * 0.4
        
        # Threat intel boost
        if threat_intel:
            avg_risk = sum(t.risk_score for t in threat_intel) / len(threat_intel)
            score += avg_risk * 0.3
        
        # Evolution context boost
        if evolution_context:
            score += min(0.3, len(evolution_context) * 0.1)
        
        return min(1.0, score)
    
    def index_dataset(self, dataset_path: str):
        """
        Index a phishing dataset into the knowledge base.
        
        Args:
            dataset_path: Path to CSV dataset
        """
        import pandas as pd
        
        print(f"Indexing dataset: {dataset_path}")
        
        df = pd.read_csv(dataset_path)
        
        for idx, row in df.iterrows():
            url = row.get('url', '')
            status = row.get('status', 'unknown')
            
            # Create DNA pattern entry
            pattern = {
                'url': url,
                'status': status,
                'index': idx,
                'features': {k: v for k, v in row.items() if k not in ['url', 'status']}
            }
            
            self.add_dna_pattern(pattern)
            
            if idx % 1000 == 0:
                print(f"Indexed {idx} patterns...")
        
        print(f"Finished indexing {len(df)} URLs")
    
    def get_statistics(self) -> Dict:
        """Get knowledge base statistics"""
        return {
            'dna_patterns': len(self.dna_patterns),
            'threat_intel': len(self.threat_intel),
            'evolution_patterns': len(self.evolution_patterns),
            'dna_index_size': self.dna_index.ntotal if self.dna_index else 0,
            'threat_index_size': self.threat_index.ntotal if self.threat_index else 0
        }


def create_sample_threat_intel() -> List[ThreatIntelligence]:
    """Create sample threat intelligence data"""
    return [
        ThreatIntelligence(
            url="http://secure-login.paypal.com.malicious.xyz",
            threat_type="credential_theft",
            campaign="Operation PhishPay",
            first_seen="2025-01-15",
            last_seen="2025-12-01",
            origin="Eastern Europe",
            description="PayPal impersonation campaign targeting login credentials",
            risk_score=0.95,
            tags=["paypal", "credential_theft", "impersonation"]
        ),
        ThreatIntelligence(
            url="https://apple-id-verify.scam.net/account",
            threat_type="account_takeover",
            campaign="Apple Phish Wave",
            first_seen="2025-06-01",
            last_seen="2025-11-15",
            origin="Asia",
            description="Apple ID verification scam harvesting account credentials",
            risk_score=0.92,
            tags=["apple", "verification", "account_takeover"]
        ),
        ThreatIntelligence(
            url="http://192.168.1.1/banking/login.php",
            threat_type="financial_fraud",
            campaign="Banking Trojan Distribution",
            first_seen="2025-03-20",
            last_seen="2025-12-10",
            origin="South America",
            description="IP-based banking phishing with credential harvesting",
            risk_score=0.98,
            tags=["banking", "ip_address", "credential_theft"]
        ),
    ]
