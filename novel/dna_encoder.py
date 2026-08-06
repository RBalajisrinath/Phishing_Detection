"""
Phishing DNA Encoder - PATENT-WORTHY NOVELTY
=============================================
Converts URLs into biological DNA-like representations.
Each URL component becomes a 'gene' with characteristics.

This is a UNIQUE approach that doesn't exist anywhere else in cybersecurity.
"""

import re
import math
from urllib.parse import urlparse
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import Counter
import numpy as np


@dataclass
class Gene:
    """Represents a single gene in the URL DNA"""
    name: str
    sequence: str
    position: int
    length: int
    entropy: float
    suspiciousness: float
    gene_type: str  # 'legitimate', 'suspicious', 'malicious'
    characteristics: Dict = field(default_factory=dict)


@dataclass
class DNASequence:
    """Complete DNA representation of a URL"""
    url: str
    genes: List[Gene]
    full_sequence: str
    entropy_profile: float
    mutation_score: float
    gene_count: int
    suspicious_genes: List[Gene] = field(default_factory=list)


class PhishingDNAEncoder:
    """
    Converts URLs into biological DNA-like representations.
    
    Each URL is treated as a DNA strand with genes representing:
    - Protocol gene (http/https)
    - Subdomain genes
    - Domain gene
    - TLD gene
    - Path genes
    - Query genes
    - Fragment genes
    
    Each gene has:
    - Nucleotide-like sequence encoding
    - Entropy signature
    - Suspiciousness score
    - Gene type classification
    """
    
    # Nucleotide mapping for URL components (like ATCG in biology)
    NUCLEOTIDE_MAP = {
        'protocol': {'http': 'AT', 'https': 'GC', 'ftp': 'TA'},
        'suspicious_level': {
            0: 'AA',   # Safe
            1: 'AT',   # Low risk
            2: 'AG',   # Medium risk
            3: 'AC',   # High risk
            4: 'TT',   # Critical risk
        }
    }
    
    # Known phishing keywords (malicious genes)
    PHISHING_GENES = {
        'login': 0.8,
        'verify': 0.9,
        'secure': 0.7,
        'account': 0.75,
        'update': 0.7,
        'confirm': 0.85,
        'password': 0.95,
        'credential': 0.9,
        'signin': 0.8,
        'auth': 0.75,
        'banking': 0.8,
        'paypal': 0.85,
        'apple': 0.8,
        'microsoft': 0.8,
        'google': 0.75,
        'amazon': 0.8,
        'netflix': 0.85,
        'facebook': 0.8,
    }
    
    # Legitimate domain patterns (good genes)
    LEGITIMATE_GENES = {
        'google.com': 0.1,
        'facebook.com': 0.1,
        'microsoft.com': 0.1,
        'apple.com': 0.1,
        'amazon.com': 0.1,
        'github.com': 0.1,
        'wikipedia.org': 0.1,
    }
    
    def __init__(self):
        self.suspicious_tlds = {
            'xyz', 'top', 'club', 'online', 'site', 'website',
            'space', 'tech', 'fun', 'pro', 'buzz', 'loan',
            'download', 'racing', 'win', 'bid', 'click',
        }
        
    def encode(self, url: str) -> DNASequence:
        """
        Convert a URL into its DNA representation.
        
        Args:
            url: The URL to encode
            
        Returns:
            DNASequence object with full genetic information
        """
        parsed = urlparse(url)
        
        # Extract URL components (genes)
        genes = []
        position = 0
        
        # Protocol gene
        protocol_gene = self._encode_protocol(parsed.scheme, position)
        genes.append(protocol_gene)
        position += 1
        
        # Subdomain genes
        subdomain_genes = self._encode_subdomains(parsed.netloc, position)
        genes.extend(subdomain_genes)
        position += len(subdomain_genes)
        
        # Domain gene
        domain_gene = self._encode_domain(parsed.netloc, position)
        genes.append(domain_gene)
        position += 1
        
        # TLD gene
        tld_gene = self._encode_tld(parsed.netloc, position)
        genes.append(tld_gene)
        position += 1
        
        # Path genes
        path_genes = self._encode_path(parsed.path, position)
        genes.extend(path_genes)
        position += len(path_genes)
        
        # Query genes
        query_genes = self._encode_query(parsed.query, position)
        genes.extend(query_genes)
        position += len(query_genes)
        
        # Fragment gene
        if parsed.fragment:
            fragment_gene = self._encode_fragment(parsed.fragment, position)
            genes.append(fragment_gene)
            position += 1
        
        # Build full sequence
        full_sequence = ''.join([g.sequence for g in genes])
        
        # Calculate overall metrics
        entropy_profile = self._calculate_entropy(full_sequence)
        mutation_score = self._calculate_mutation_score(genes)
        suspicious_genes = [g for g in genes if g.suspiciousness > 0.5]
        
        return DNASequence(
            url=url,
            genes=genes,
            full_sequence=full_sequence,
            entropy_profile=entropy_profile,
            mutation_score=mutation_score,
            gene_count=len(genes),
            suspicious_genes=suspicious_genes
        )
    
    def _encode_protocol(self, protocol: str, position: int) -> Gene:
        """Encode the protocol component"""
        sequence = self.NUCLEOTIDE_MAP['protocol'].get(protocol, 'NN')
        suspiciousness = 0.0 if protocol == 'https' else 0.3
        
        return Gene(
            name='protocol',
            sequence=sequence,
            position=position,
            length=len(sequence),
            entropy=self._calculate_entropy(sequence),
            suspiciousness=suspiciousness,
            gene_type='legitimate' if protocol == 'https' else 'suspicious',
            characteristics={'protocol': protocol}
        )
    
    def _encode_subdomains(self, netloc: str, start_position: int) -> List[Gene]:
        """Encode subdomain components"""
        genes = []
        parts = netloc.split('.')
        
        # Remove domain and TLD (last two parts)
        subdomains = parts[:-2] if len(parts) > 2 else []
        
        for i, sub in enumerate(subdomains):
            if sub:
                # Calculate suspiciousness based on content
                suspiciousness = self._calculate_gene_suspiciousness(sub)
                sequence = self._text_to_nucleotide(sub)
                
                genes.append(Gene(
                    name=f'subdomain_{i}',
                    sequence=sequence,
                    position=start_position + i,
                    length=len(sub),
                    entropy=self._calculate_entropy(sub),
                    suspiciousness=suspiciousness,
                    gene_type=self._classify_gene(suspiciousness),
                    characteristics={'subdomain': sub}
                ))
        
        return genes
    
    def _encode_domain(self, netloc: str, position: int) -> Gene:
        """Encode the main domain"""
        parts = netloc.split('.')
        domain = parts[0] if parts else netloc
        
        # Check if domain is in legitimate list
        is_legitimate = any(
            netloc.endswith(legit) for legit in self.LEGITIMATE_GENES.keys()
        )
        
        # Calculate suspiciousness
        if is_legitimate:
            suspiciousness = 0.1
        else:
            suspiciousness = self._calculate_gene_suspiciousness(domain)
        
        sequence = self._text_to_nucleotide(domain)
        
        return Gene(
            name='domain',
            sequence=sequence,
            position=position,
            length=len(domain),
            entropy=self._calculate_entropy(domain),
            suspiciousness=suspiciousness,
            gene_type='legitimate' if is_legitimate else self._classify_gene(suspiciousness),
            characteristics={'domain': domain, 'is_known_legitimate': is_legitimate}
        )
    
    def _encode_tld(self, netloc: str, position: int) -> Gene:
        """Encode the TLD (Top-Level Domain)"""
        parts = netloc.split('.')
        tld = parts[-1] if parts else ''
        
        # Check if TLD is suspicious
        is_suspicious_tld = tld.lower() in self.suspicious_tlds
        suspiciousness = 0.7 if is_suspicious_tld else 0.1
        
        sequence = self._text_to_nucleotide(tld)
        
        return Gene(
            name='tld',
            sequence=sequence,
            position=position,
            length=len(tld),
            entropy=self._calculate_entropy(tld),
            suspiciousness=suspiciousness,
            gene_type='malicious' if is_suspicious_tld else 'legitimate',
            characteristics={'tld': tld, 'is_suspicious': is_suspicious_tld}
        )
    
    def _encode_path(self, path: str, start_position: int) -> List[Gene]:
        """Encode URL path components"""
        genes = []
        
        if not path or path == '/':
            return genes
        
        # Split path into segments
        segments = [s for s in path.split('/') if s]
        
        for i, segment in enumerate(segments):
            suspiciousness = self._calculate_gene_suspiciousness(segment)
            sequence = self._text_to_nucleotide(segment)
            
            genes.append(Gene(
                name=f'path_{i}',
                sequence=sequence,
                position=start_position + i,
                length=len(segment),
                entropy=self._calculate_entropy(segment),
                suspiciousness=suspiciousness,
                gene_type=self._classify_gene(suspiciousness),
                characteristics={'path_segment': segment}
            ))
        
        return genes
    
    def _encode_query(self, query: str, start_position: int) -> List[Gene]:
        """Encode query string parameters"""
        genes = []
        
        if not query:
            return genes
        
        # Parse query parameters
        params = query.split('&')
        
        for i, param in enumerate(params):
            suspiciousness = self._calculate_gene_suspiciousness(param)
            sequence = self._text_to_nucleotide(param)
            
            genes.append(Gene(
                name=f'query_{i}',
                sequence=sequence,
                position=start_position + i,
                length=len(param),
                entropy=self._calculate_entropy(param),
                suspiciousness=suspiciousness,
                gene_type=self._classify_gene(suspiciousness),
                characteristics={'query_param': param}
            ))
        
        return genes
    
    def _encode_fragment(self, fragment: str, position: int) -> Gene:
        """Encode URL fragment"""
        suspiciousness = self._calculate_gene_suspiciousness(fragment)
        sequence = self._text_to_nucleotide(fragment)
        
        return Gene(
            name='fragment',
            sequence=sequence,
            position=position,
            length=len(fragment),
            entropy=self._calculate_entropy(fragment),
            suspiciousness=suspiciousness,
            gene_type=self._classify_gene(suspiciousness),
            characteristics={'fragment': fragment}
        )
    
    def _text_to_nucleotide(self, text: str) -> str:
        """
        Convert text to nucleotide-like sequence.
        Uses character properties to map to ATCG-like encoding.
        """
        if not text:
            return ''
        
        nucleotides = []
        for char in text.lower():
            if char.isalpha():
                # Map letters to nucleotides based on position in alphabet
                idx = ord(char) - ord('a')
                if idx < 7:
                    nucleotides.append('A')
                elif idx < 14:
                    nucleotides.append('T')
                elif idx < 21:
                    nucleotides.append('G')
                else:
                    nucleotides.append('C')
            elif char.isdigit():
                nucleotides.append('N')  # Numeric positions
            elif char in '-_':
                nucleotides.append('R')  # Separator
            elif char in '?=&':
                nucleotides.append('Q')  # Query marker
            else:
                nucleotides.append('X')  # Special character
        
        return ''.join(nucleotides)
    
    def _calculate_gene_suspiciousness(self, text: str) -> float:
        """Calculate how suspicious a gene (URL component) is"""
        text_lower = text.lower()
        
        # Check against known phishing genes
        for keyword, score in self.PHISHING_GENES.items():
            if keyword in text_lower:
                return score
        
        # Check for suspicious patterns
        if re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$', text):
            return 0.95  # IP address
        
        if len(text) > 50:
            return 0.6  # Unusually long component
        
        if text.count('-') > 3:
            return 0.5  # Many hyphens
        
        if re.search(r'[A-Z]{3,}', text):
            return 0.4  # All caps sequences
        
        return 0.1  # Default low suspicion
    
    def _classify_gene(self, suspiciousness: float) -> str:
        """Classify gene type based on suspiciousness score"""
        if suspiciousness < 0.3:
            return 'legitimate'
        elif suspiciousness < 0.6:
            return 'suspicious'
        else:
            return 'malicious'
    
    def _calculate_entropy(self, text: str) -> float:
        """Calculate Shannon entropy of text"""
        if not text:
            return 0.0
        
        frequencies = Counter(text)
        length = len(text)
        
        entropy = 0.0
        for freq in frequencies.values():
            p = freq / length
            if p > 0:
                entropy -= p * math.log2(p)
        
        return entropy
    
    def _calculate_mutation_score(self, genes: List[Gene]) -> float:
        """
        Calculate how much this URL 'mutates' from typical patterns.
        Higher score = more mutations = more suspicious.
        """
        if not genes:
            return 0.0
        
        suspicious_count = sum(1 for g in genes if g.suspiciousness > 0.5)
        malicious_count = sum(1 for g in genes if g.gene_type == 'malicious')
        
        base_score = suspicious_count / len(genes)
        mutation_penalty = malicious_count * 0.1
        
        return min(1.0, base_score + mutation_penalty)
    
    def calculate_genetic_distance(self, dna1: DNASequence, dna2: DNASequence) -> float:
        """
        Calculate genetic distance between two URL DNAs.
        Like measuring evolutionary distance between species.
        
        Returns value between 0 (identical) and 1 (completely different)
        """
        # Compare gene sequences using Levenshtein-like distance
        seq1 = dna1.full_sequence
        seq2 = dna2.full_sequence
        
        max_len = max(len(seq1), len(seq2))
        if max_len == 0:
            return 0.0
        
        # Simple character-wise comparison
        matches = sum(1 for a, b in zip(seq1, seq2) if a == b)
        similarity = matches / max_len
        
        return 1.0 - similarity
    
    def detect_malicious_genes(self, dna: DNASequence) -> List[Dict]:
        """
        Identify which 'genes' in the URL are malicious.
        Returns detailed information about each malicious gene.
        """
        malicious_genes = []
        
        for gene in dna.genes:
            if gene.suspiciousness > 0.5:
                malicious_genes.append({
                    'name': gene.name,
                    'sequence': gene.sequence,
                    'position': gene.position,
                    'suspiciousness': gene.suspiciousness,
                    'gene_type': gene.gene_type,
                    'characteristics': gene.characteristics,
                    'risk_level': self._get_risk_level(gene.suspiciousness)
                })
        
        return sorted(malicious_genes, key=lambda x: x['suspiciousness'], reverse=True)
    
    def _get_risk_level(self, suspiciousness: float) -> str:
        """Convert suspiciousness score to risk level"""
        if suspiciousness < 0.3:
            return 'LOW'
        elif suspiciousness < 0.6:
            return 'MEDIUM'
        elif suspiciousness < 0.8:
            return 'HIGH'
        else:
            return 'CRITICAL'
    
    def get_dna_features(self, dna: DNASequence) -> np.ndarray:
        """
        Convert DNA to feature vector for ML models.
        Returns a fixed-size numerical representation.
        """
        features = []
        
        # Basic metrics
        features.append(dna.entropy_profile)
        features.append(dna.mutation_score)
        features.append(dna.gene_count)
        features.append(len(dna.suspicious_genes))
        
        # Gene type distribution
        gene_types = [g.gene_type for g in dna.genes]
        features.append(gene_types.count('legitimate') / max(len(gene_types), 1))
        features.append(gene_types.count('suspicious') / max(len(gene_types), 1))
        features.append(gene_types.count('malicious') / max(len(gene_types), 1))
        
        # Suspiciousness statistics
        suspiciousness_scores = [g.suspiciousness for g in dna.genes]
        if suspiciousness_scores:
            features.append(np.mean(suspiciousness_scores))
            features.append(np.max(suspiciousness_scores))
            features.append(np.std(suspiciousness_scores))
        else:
            features.extend([0.0, 0.0, 0.0])
        
        # Sequence length statistics
        sequence_lengths = [g.length for g in dna.genes]
        if sequence_lengths:
            features.append(np.mean(sequence_lengths))
            features.append(np.max(sequence_lengths))
        else:
            features.extend([0.0, 0.0])
        
        # Entropy statistics
        entropy_values = [g.entropy for g in dna.genes]
        if entropy_values:
            features.append(np.mean(entropy_values))
            features.append(np.max(entropy_values))
        else:
            features.extend([0.0, 0.0])
        
        return np.array(features[:20])  # Return fixed-size feature vector
    
    def batch_encode(self, urls: List[str]) -> List[DNASequence]:
        """Encode multiple URLs at once"""
        return [self.encode(url) for url in urls]
    
    def to_json(self, dna: DNASequence) -> Dict:
        """Convert DNA sequence to JSON-serializable dict"""
        return {
            'url': dna.url,
            'full_sequence': dna.full_sequence,
            'entropy_profile': dna.entropy_profile,
            'mutation_score': dna.mutation_score,
            'gene_count': dna.gene_count,
            'suspicious_gene_count': len(dna.suspicious_genes),
            'genes': [
                {
                    'name': g.name,
                    'sequence': g.sequence,
                    'position': g.position,
                    'suspiciousness': g.suspiciousness,
                    'gene_type': g.gene_type
                }
                for g in dna.genes
            ]
        }
