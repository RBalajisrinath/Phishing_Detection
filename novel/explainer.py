"""
DNA Explainer - Explainable AI for Phishing Detection
=====================================================
Generates detailed, human-readable explanations of phishing detection.
Shows exactly which parts of a URL are malicious.

This is UNIQUE - no other system provides gene-level explanations.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
import json


@dataclass
class ExplanationReport:
    """Complete explanation report for a URL analysis"""
    url: str
    verdict: str
    confidence: float
    risk_level: str
    malicious_genes: List[Dict]
    dna_analysis: Dict
    similar_threats: List[Dict]
    recommendations: List[str]
    report_text: str


class DNAExplainer:
    """
    Generates detailed explanations of phishing detection.
    
    Shows users:
    1. Which 'genes' (URL components) are malicious
    2. Why each gene is suspicious
    3. Similar known threats
    4. What to do about it
    """
    
    RISK_LEVELS = {
        'LOW': {'color': 'GREEN', 'icon': '✅', 'action': 'Likely Safe'},
        'MEDIUM': {'color': 'YELLOW', 'icon': '⚠️', 'action': 'Exercise Caution'},
        'HIGH': {'color': 'ORANGE', 'icon': '🔶', 'action': 'Likely Phishing'},
        'CRITICAL': {'color': 'RED', 'icon': '🚨', 'action': 'Definite Phishing'}
    }
    
    GENE_EXPLANATIONS = {
        'protocol': {
            'legitimate': 'Uses secure HTTPS protocol',
            'suspicious': 'Uses unencrypted HTTP protocol',
            'malicious': 'Uses unencrypted HTTP - data can be intercepted'
        },
        'subdomain': {
            'legitimate': 'Normal subdomain structure',
            'suspicious': 'Contains suspicious subdomain',
            'malicious': 'Subdomain designed to impersonate legitimate site'
        },
        'domain': {
            'legitimate': 'Known legitimate domain',
            'suspicious': 'Unrecognized domain',
            'malicious': 'Domain registered recently or associated with phishing'
        },
        'tld': {
            'legitimate': 'Standard TLD (.com, .org, .net)',
            'suspicious': 'Less common TLD',
            'malicious': 'TLD commonly used by phishing sites (.xyz, .top, .club)'
        },
        'path': {
            'legitimate': 'Normal URL path',
            'suspicious': 'Path contains suspicious keywords',
            'malicious': 'Path designed to mimic legitimate login pages'
        },
        'query': {
            'legitimate': 'Standard query parameters',
            'suspicious': 'Query contains suspicious data',
            'malicious': 'Query used for credential harvesting'
        },
        'fragment': {
            'legitimate': 'Normal URL fragment',
            'suspicious': 'Fragment contains suspicious content',
            'malicious': 'Fragment used for malicious purposes'
        }
    }
    
    def __init__(self):
        pass
    
    def explain(
        self,
        url: str,
        dna_sequence=None,
        rag_result=None,
        ml_prediction: Dict = None
    ) -> ExplanationReport:
        """
        Generate comprehensive explanation for URL analysis.
        
        Args:
            url: URL being analyzed
            dna_sequence: DNA sequence object
            rag_result: RAG analysis result
            ml_prediction: ML model prediction
            
        Returns:
            ExplanationReport with full explanation
        """
        # Determine verdict
        verdict, confidence = self._determine_verdict(
            dna_sequence, rag_result, ml_prediction
        )
        
        # Get risk level
        risk_level = self._get_risk_level(confidence)
        
        # Analyze malicious genes
        malicious_genes = self._analyze_malicious_genes(dna_sequence)
        
        # DNA analysis summary
        dna_analysis = self._summarize_dna(dna_sequence)
        
        # Similar threats
        similar_threats = self._get_similar_threats(rag_result)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            verdict, risk_level, malicious_genes
        )
        
        # Generate full report text
        report_text = self._generate_report_text(
            url, verdict, confidence, risk_level,
            malicious_genes, dna_analysis, similar_threats, recommendations
        )
        
        return ExplanationReport(
            url=url,
            verdict=verdict,
            confidence=confidence,
            risk_level=risk_level,
            malicious_genes=malicious_genes,
            dna_analysis=dna_analysis,
            similar_threats=similar_threats,
            recommendations=recommendations,
            report_text=report_text
        )
    
    def _determine_verdict(
        self,
        dna_sequence,
        rag_result,
        ml_prediction: Dict
    ) -> tuple:
        """Determine final verdict from all sources"""
        scores = []
        
        # DNA mutation score
        if dna_sequence:
            scores.append(dna_sequence.mutation_score)
        
        # RAG confidence
        if rag_result:
            scores.append(rag_result.confidence_score)
        
        # ML prediction
        if ml_prediction and 'phishing_probability' in ml_prediction:
            scores.append(ml_prediction['phishing_probability'])
        
        if not scores:
            return 'Unknown', 0.0
        
        # Weighted average
        avg_score = sum(scores) / len(scores)
        
        if avg_score > 0.7:
            return 'Phishing', avg_score
        elif avg_score > 0.4:
            return 'Suspicious', avg_score
        else:
            return 'Likely Legitimate', 1 - avg_score
    
    def _get_risk_level(self, confidence: float) -> str:
        """Convert confidence to risk level"""
        if confidence < 0.3:
            return 'LOW'
        elif confidence < 0.6:
            return 'MEDIUM'
        elif confidence < 0.8:
            return 'HIGH'
        else:
            return 'CRITICAL'
    
    def _analyze_malicious_genes(self, dna_sequence) -> List[Dict]:
        """Analyze which genes are malicious and why"""
        if not dna_sequence:
            return []
        
        malicious_genes = []
        
        for gene in dna_sequence.genes:
            if gene.suspiciousness > 0.4:
                # Get explanation for this gene type
                gene_type = gene.name.split('_')[0] if '_' in gene.name else gene.name
                explanations = self.GENE_EXPLANATIONS.get(gene_type, {})
                
                if gene.gene_type == 'malicious':
                    explanation = explanations.get('malicious', 'Suspicious pattern detected')
                elif gene.gene_type == 'suspicious':
                    explanation = explanations.get('suspicious', 'Potentially risky')
                else:
                    explanation = explanations.get('legitimate', 'Normal')
                
                malicious_genes.append({
                    'name': gene.name,
                    'position': gene.position,
                    'sequence': gene.sequence,
                    'suspiciousness': gene.suspiciousness,
                    'gene_type': gene.gene_type,
                    'explanation': explanation,
                    'risk_level': self._get_risk_level(gene.suspiciousness),
                    'characteristics': gene.characteristics
                })
        
        return sorted(malicious_genes, key=lambda x: x['suspiciousness'], reverse=True)
    
    def _summarize_dna(self, dna_sequence) -> Dict:
        """Summarize DNA analysis"""
        if not dna_sequence:
            return {}
        
        return {
            'full_sequence': dna_sequence.full_sequence[:100] + '...' if len(dna_sequence.full_sequence) > 100 else dna_sequence.full_sequence,
            'entropy_profile': round(dna_sequence.entropy_profile, 4),
            'mutation_score': round(dna_sequence.mutation_score, 4),
            'gene_count': dna_sequence.gene_count,
            'suspicious_gene_count': len(dna_sequence.suspicious_genes),
            'suspicious_percentage': round(
                len(dna_sequence.suspicious_genes) / max(dna_sequence.gene_count, 1) * 100, 2
            )
        }
    
    def _get_similar_threats(self, rag_result) -> List[Dict]:
        """Extract similar threats from RAG result"""
        if not rag_result:
            return []
        
        threats = []
        for pattern in rag_result.similar_patterns[:3]:
            threats.append({
                'url': pattern.get('url', 'N/A'),
                'similarity': pattern.get('similarity_score', 0),
                'status': pattern.get('status', 'unknown')
            })
        
        return threats
    
    def _generate_recommendations(
        self,
        verdict: str,
        risk_level: str,
        malicious_genes: List[Dict]
    ) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        if verdict == 'Phishing' or risk_level in ['HIGH', 'CRITICAL']:
            recommendations.append("🚫 DO NOT enter any personal information on this site")
            recommendations.append("🚫 DO NOT click on any links or download files")
            recommendations.append("🚫 DO NOT provide login credentials or financial information")
            
            if malicious_genes:
                top_threats = [g['name'] for g in malicious_genes[:3]]
                recommendations.append(f"🔍 Suspicious elements detected: {', '.join(top_threats)}")
            
            recommendations.append("📧 Report this URL to your IT security team")
            recommendations.append("🔗 Check the URL carefully - look for misspellings or unusual domains")
            
        elif verdict == 'Suspicious':
            recommendations.append("⚠️ Exercise caution with this URL")
            recommendations.append("🔍 Verify the URL before entering any information")
            recommendations.append("🔒 Ensure the site uses HTTPS before submitting data")
            recommendations.append("📞 Contact the legitimate organization directly if unsure")
            
        else:
            recommendations.append("✅ This URL appears to be legitimate")
            recommendations.append("🔒 Always verify you're on the correct website before entering data")
            recommendations.append("🛡️ Keep your browser and security software updated")
        
        return recommendations
    
    def _generate_report_text(
        self,
        url: str,
        verdict: str,
        confidence: float,
        risk_level: str,
        malicious_genes: List[Dict],
        dna_analysis: Dict,
        similar_threats: List[Dict],
        recommendations: List[str]
    ) -> str:
        """Generate the full ASCII report text"""
        risk_info = self.RISK_LEVELS.get(risk_level, self.RISK_LEVELS['MEDIUM'])
        
        lines = []
        lines.append("=" * 70)
        lines.append("🧬 PHISHGUARD AI - DNA ANALYSIS REPORT")
        lines.append("=" * 70)
        lines.append("")
        
        # URL being analyzed
        lines.append(f"📍 URL: {url}")
        lines.append(f"🕐 Analysis Time: {self._get_timestamp()}")
        lines.append("")
        
        # Verdict
        lines.append("─" * 70)
        lines.append(f"🎯 VERDICT: {risk_info['icon']} {verdict}")
        lines.append(f"📊 Confidence: {confidence:.1%}")
        lines.append(f"⚠️ Risk Level: {risk_level}")
        lines.append(f"💡 Action: {risk_info['action']}")
        lines.append("─" * 70)
        lines.append("")
        
        # DNA Analysis
        if dna_analysis:
            lines.append("🧬 DNA ANALYSIS:")
            lines.append(f"   Full Sequence: {dna_analysis.get('full_sequence', 'N/A')}")
            lines.append(f"   Entropy Profile: {dna_analysis.get('entropy_profile', 0):.4f}")
            lines.append(f"   Mutation Score: {dna_analysis.get('mutation_score', 0):.4f}")
            lines.append(f"   Gene Count: {dna_analysis.get('gene_count', 0)}")
            lines.append(f"   Suspicious Genes: {dna_analysis.get('suspicious_gene_count', 0)} ({dna_analysis.get('suspicious_percentage', 0):.1f}%)")
            lines.append("")
        
        # Malicious Genes
        if malicious_genes:
            lines.append("🔬 MALICIOUS GENES DETECTED:")
            lines.append("─" * 70)
            
            for i, gene in enumerate(malicious_genes[:5], 1):
                lines.append(f"   [{i}] Gene: {gene['name']}")
                lines.append(f"       Position: {gene['position']}")
                lines.append(f"       Sequence: {gene['sequence']}")
                lines.append(f"       Suspiciousness: {gene['suspiciousness']:.2%}")
                lines.append(f"       Risk Level: {gene['risk_level']}")
                lines.append(f"       Explanation: {gene['explanation']}")
                lines.append("")
        
        # Similar Threats
        if similar_threats:
            lines.append("🔗 SIMILAR KNOWN THREATS:")
            lines.append("─" * 70)
            
            for i, threat in enumerate(similar_threats, 1):
                lines.append(f"   [{i}] URL: {threat['url']}")
                lines.append(f"       Similarity: {threat['similarity']:.1%}")
                lines.append(f"       Status: {threat['status']}")
                lines.append("")
        
        # Recommendations
        lines.append("💡 RECOMMENDATIONS:")
        lines.append("─" * 70)
        for rec in recommendations:
            lines.append(f"   {rec}")
        lines.append("")
        
        lines.append("=" * 70)
        lines.append("Report generated by PhishGuard AI - Phishing DNA Analysis System")
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def _get_timestamp(self) -> str:
        """Get formatted timestamp"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def to_json(self, report: ExplanationReport) -> Dict:
        """Convert report to JSON-serializable dict"""
        return {
            'url': report.url,
            'verdict': report.verdict,
            'confidence': report.confidence,
            'risk_level': report.risk_level,
            'malicious_genes': report.malicious_genes,
            'dna_analysis': report.dna_analysis,
            'similar_threats': report.similar_threats,
            'recommendations': report.recommendations
        }
    
    def generate_html_report(self, report: ExplanationReport) -> str:
        """Generate HTML version of the report"""
        risk_info = self.RISK_LEVELS.get(report.risk_level, self.RISK_LEVELS['MEDIUM'])
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>PhishGuard AI Analysis Report</title>
    <style>
        body {{ font-family: 'Courier New', monospace; background: #1a1a2e; color: #e0e0e0; padding: 20px; }}
        .container {{ max-width: 800px; margin: 0 auto; }}
        .header {{ background: #16213e; padding: 20px; border-radius: 10px; margin-bottom: 20px; }}
        .verdict {{ font-size: 24px; font-weight: bold; padding: 15px; border-radius: 5px; margin: 10px 0; }}
        .verdict.phishing {{ background: #ff4444; color: white; }}
        .verdict.suspicious {{ background: #ffaa00; color: black; }}
        .verdict.safe {{ background: #44ff44; color: black; }}
        .gene {{ background: #0f3460; padding: 10px; margin: 5px 0; border-radius: 5px; }}
        .gene.malicious {{ border-left: 4px solid #ff4444; }}
        .gene.suspicious {{ border-left: 4px solid #ffaa00; }}
        .recommendation {{ padding: 8px; margin: 5px 0; background: #1a1a2e; border-radius: 3px; }}
        .section {{ margin: 20px 0; }}
        .section h3 {{ color: #00d4ff; border-bottom: 1px solid #00d4ff; padding-bottom: 5px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧬 PhishGuard AI - DNA Analysis Report</h1>
            <p>URL: {report.url}</p>
        </div>
        
        <div class="verdict {report.verdict.lower().replace(' ', '-')}">
            {risk_info['icon']} {report.verdict} (Confidence: {report.confidence:.1%})
        </div>
        
        <div class="section">
            <h3>DNA Analysis</h3>
            <p>Mutation Score: {report.dna_analysis.get('mutation_score', 0):.4f}</p>
            <p>Suspicious Genes: {report.dna_analysis.get('suspicious_gene_count', 0)}/{report.dna_analysis.get('gene_count', 0)}</p>
        </div>
        
        <div class="section">
            <h3>Malicious Genes Detected</h3>
            {''.join(f'<div class="gene {g["gene_type"]}"><strong>{g["name"]}</strong>: {g["explanation"]} (Risk: {g["risk_level"]})</div>' for g in report.malicious_genes[:5])}
        </div>
        
        <div class="section">
            <h3>Recommendations</h3>
            {''.join(f'<div class="recommendation">{r}</div>' for r in report.recommendations)}
        </div>
    </div>
</body>
</html>
"""
        return html
