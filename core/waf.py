"""
PhishGuard AI - Web Application Firewall (WAF)
==============================================
Protects against:
- SQL Injection (SQLi)
- Cross-Site Scripting (XSS)
- Path Traversal
- Command Injection
- Server-Side Request Forgery (SSRF)
- LDAP Injection
- XML/XXE Injection
- Header Injection
"""

import re
from typing import Dict, List, Tuple
from urllib.parse import urlparse, parse_qs, unquote


class WAFScanner:
    """
    Web Application Firewall scanner.
    Detects malicious patterns in URLs and queries.
    """
    
    # ============================================================================
    # SQL Injection Patterns
    # ============================================================================
    SQLI_PATTERNS = [
        # Basic SQL injection
        (r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|EXEC|EXECUTE|UNION|DECLARE|CAST|CONVERT|TRUNCATE)\b)", "SQL Keyword"),
        (r"(--|#|\/\*|\*\/)", "SQL Comment"),
        (r"(\b(OR|AND)\b\s+\d+\s*=\s*\d+)", "SQL Tautology"),
        (r"('\s*(OR|AND)\s+')", "SQL String Tautology"),
        (r"(;\s*(DROP|DELETE|UPDATE|INSERT|ALTER))", "SQL Stacked Queries"),
        (r"(\bWAITFOR\b\s+DELAY\b)", "SQL Time-Based"),
        (r"(\bBENCHMARK\s*\()", "SQL Time-Based"),
        (r"(\bSLEEP\s*\()", "SQL Time-Based"),
        (r"(CHAR\s*\()", "SQL Char Encoding"),
        (r"(0x[0-9a-fA-F]+)", "SQL Hex Encoding"),
        (r"(\bLOAD_FILE\s*\()", "SQL File Access"),
        (r"(\bINTO\s+(OUTFILE|DUMPFILE))", "SQL File Write"),
        (r"(CONCAT\s*\()", "SQL String Concatenation"),
        (r"(\bGROUP\s+BY\b.*\bHAVING\b)", "SQL Group By"),
        (r"(\bORDER\s+BY\s+\d+)", "SQL Order By"),
        (r"( information_schema|sys\.|mysql\.)", "SQL System Tables"),
        (r"(\b(OR|AND)\b\s+['\"]?\w+['\"]?\s*=\s*['\"]?\w+['\"]?)", "SQL Comparison"),
    ]
    
    # ============================================================================
    # XSS Patterns
    # ============================================================================
    XSS_PATTERNS = [
        # Script injection
        (r"(<script[^>]*>)", "XSS Script Tag"),
        (r"(javascript\s*:)", "XSS JavaScript URI"),
        (r"(vbscript\s*:)", "XSS VBScript URI"),
        (r"(data\s*:\s*text/html)", "XSS Data URI"),
        (r"(on\w+\s*=)", "XSS Event Handler"),
        (r"(onerror\s*=)", "XSS OnError"),
        (r"(onload\s*=)", "XSS OnLoad"),
        (r"(onclick\s*=)", "XSS OnClick"),
        (r"(onmouseover\s*=)", "XSS OnMouseOver"),
        (r"(onfocus\s*=)", "XSS OnFocus"),
        (r"(onblur\s*=)", "XSS OnBlur"),
        (r"(onsubmit\s*=)", "XSS OnSubmit"),
        (r"(onchange\s*=)", "XSS OnChange"),
        (r"(onkeydown\s*=)", "XSS OnKeyDown"),
        (r"(onkeyup\s*=)", "XSS OnKeyUp"),
        (r"(onkeypress\s*=)", "XSS OnKeyPress"),
        # HTML injection
        (r"(<iframe[^>]*>)", "XSS Iframe"),
        (r"(<object[^>]*>)", "XSS Object"),
        (r"(<embed[^>]*>)", "XSS Embed"),
        (r"(<applet[^>]*>)", "XSS Applet"),
        (r"(<form[^>]*>)", "XSS Form"),
        (r"(<svg[^>]*onload)", "XSS SVG"),
        (r"(<img[^>]*onerror)", "XSS Image"),
        (r"(<body[^>]*onload)", "XSS Body"),
        (r"(<link[^>]*>)", "XSS Link"),
        (r"(<meta[^>]*>)", "XSS Meta"),
        # Expression/eval
        (r"(eval\s*\()", "XSS Eval"),
        (r"(expression\s*\()", "XSS Expression"),
        (r"(document\s*\.\s*(cookie|write|location))", "XSS Document Access"),
        (r"(window\s*\.\s*(location|open|eval))", "XSS Window Access"),
        (r"(\balert\s*\()", "XSS Alert"),
        (r"(\bconfirm\s*\()", "XSS Confirm"),
        (r"(\bprompt\s*\()", "XSS Prompt"),
    ]
    
    # ============================================================================
    # Path Traversal Patterns
    # ============================================================================
    PATH_TRAVERSAL_PATTERNS = [
        (r"(\.\.\/|\.\.\\)", "Path Traversal"),
        (r"(\.\.%2[fF]|%2[eE]%2[eE]%2[fF])", "Path Traversal Encoded"),
        (r"(\.\.%5[cC]|%2[eE]%2[eE]%5[cC])", "Path Traversal Encoded Backslash"),
        (r"(%2[eE]%2[eE])", "Double Dot Encoded"),
        (r"(\.\.\/\.\.\/)", "Multiple Path Traversal"),
        (r"(\.\.\\\.\.\\)", "Multiple Path Traversal Backslash"),
        (r"(\/etc\/passwd)", "Linux Path Traversal"),
        (r"(\/etc\/shadow)", "Linux Path Traversal"),
        (r"(\/proc\/self)", "Linux Proc Traversal"),
        (r"(C:\\|D:\\|E:\\)", "Windows Path Traversal"),
        (r"(win\.ini|system\.ini)", "Windows File Traversal"),
        (r"(\.\.\/\.\.\/\.\.\/)", "Deep Path Traversal"),
    ]
    
    # ============================================================================
    # Command Injection Patterns
    # ============================================================================
    COMMAND_INJECTION_PATTERNS = [
        (r"(;\s*\w+\s)", "Command Separation"),
        (r"(\|\s*\w+)", "Pipe Command"),
        (r"(\|\|)", "OR Command"),
        (r"(&&)", "AND Command"),
        (r"(`[^`]+`)", "Backtick Command"),
        (r"(\$\([^)]+\))", "Dollar Paren Command"),
        (r"(\/bin\/(sh|bash|csh|ksh))", "Shell Execution"),
        (r"(cmd\.exe|command\.com)", "Windows Command"),
        (r"(powershell)", "PowerShell"),
        (r"(python|perl|ruby|php)\s+-e", "Script Execution"),
        (r"(wget|curl)\s+", "Download Command"),
        (r"(nc|netcat)\s+", "Netcat Command"),
        (r"(chmod|chown|chgrp)\s+", "Permission Command"),
        (r"(rm\s+-rf)", "Delete Command"),
        (r"(mkfs|fdisk|dd\s+if=)", "Disk Command"),
    ]
    
    # ============================================================================
    # SSRF Patterns
    # ============================================================================
    SSRF_PATTERNS = [
        (r"(127\.0\.0\.1|localhost)", "SSRF Localhost"),
        (r"(192\.168\.\d+\.\d+)", "SSRF Private IP"),
        (r"(10\.\d+\.\d+\.\d+)", "SSRF Private IP"),
        (r"(172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)", "SSRF Private IP"),
        (r"(0\.0\.0\.0)", "SSRF Zero IP"),
        (r"(metadata\.google\.internal)", "SSRF Cloud Metadata"),
        (r"(169\.254\.169\.254)", "SSRF AWS Metadata"),
        (r"(file\s*:)", "SSRF File Protocol"),
        (r"(ftp\s*:)", "SSRF FTP Protocol"),
        (r"(gopher\s*:)", "SSRF Gopher Protocol"),
        (r"(dict\s*:)", "SSRF Dict Protocol"),
    ]
    
    # ============================================================================
    # LDAP Injection Patterns
    # ============================================================================
    LDAP_PATTERNS = [
        (r"\*\)\(", "LDAP Wildcard"),
        (r"\)\(\*", "LDAP Wildcard"),
        (r"\(\|", "LDAP Operator"),
        (r"\(\&", "LDAP Operator"),
        (r"\(\!", "LDAP Negation"),
    ]
    
    # ============================================================================
    # XML/XXE Patterns
    # ============================================================================
    XXE_PATTERNS = [
        (r"(<!DOCTYPE[^>]*\[)", "XXE DOCTYPE"),
        (r"(<!ENTITY[^>]*>)", "XXE ENTITY"),
        (r"(SYSTEM\s+['\"])", "XXE SYSTEM"),
        (r"(PUBLIC\s+['\"])", "XXE PUBLIC"),
        (r"(file:\/\/\/)", "XXE File Protocol"),
        (r"(php:\/\/filter)", "XXE PHP Filter"),
    ]
    
    # ============================================================================
    # Header Injection Patterns
    # ============================================================================
    HEADER_INJECTION_PATTERNS = [
        (r"(\r\n|\n|\r)", "Header CRLF Injection"),
        (r"(%0[dDaA]%0[dDaA])", "Encoded CRLF Injection"),
        (r"(Content-Type\s*:)", "Header Injection"),
        (r"(Location\s*:)", "Header Injection"),
        (r"(Set-Cookie\s*:)", "Header Injection"),
    ]
    
    def __init__(self):
        self.all_patterns = {
            'sql_injection': self.SQLI_PATTERNS,
            'xss': self.XSS_PATTERNS,
            'path_traversal': self.PATH_TRAVERSAL_PATTERNS,
            'command_injection': self.COMMAND_INJECTION_PATTERNS,
            'ssrf': self.SSRF_PATTERNS,
            'ldap_injection': self.LDAP_PATTERNS,
            'xxe': self.XXE_PATTERNS,
            'header_injection': self.HEADER_INJECTION_PATTERNS,
        }
    
    def scan_url(self, url: str) -> Dict:
        """
        Comprehensive URL security scan.
        Returns detailed security analysis.
        """
        result = {
            'url': url,
            'is_safe': True,
            'threats': [],
            'risk_level': 'LOW',
            'risk_score': 0.0,
            'details': {}
        }
        
        # Decode URL for analysis
        decoded_url = unquote(url)
        
        # Parse URL
        try:
            parsed = urlparse(decoded_url)
        except Exception:
            result['is_safe'] = False
            result['threats'].append({'type': 'invalid_url', 'severity': 'HIGH'})
            return result
        
        # Scan each category
        total_score = 0.0
        
        for category, patterns in self.all_patterns.items():
            category_threats = []
            
            for pattern, threat_name in patterns:
                # Check URL
                matches = re.findall(pattern, decoded_url, re.IGNORECASE)
                if matches:
                    category_threats.append({
                        'name': threat_name,
                        'pattern': pattern,
                        'matches': matches[:3]  # Limit matches
                    })
                
                # Check query parameters
                if parsed.query:
                    query_matches = re.findall(pattern, parsed.query, re.IGNORECASE)
                    if query_matches:
                        category_threats.append({
                            'name': f'{threat_name} (in query)',
                            'pattern': pattern,
                            'matches': query_matches[:3]
                        })
                
                # Check path
                if parsed.path:
                    path_matches = re.findall(pattern, parsed.path, re.IGNORECASE)
                    if path_matches:
                        category_threats.append({
                            'name': f'{threat_name} (in path)',
                            'pattern': pattern,
                            'matches': path_matches[:3]
                        })
            
            if category_threats:
                severity = self._calculate_severity(category, len(category_threats))
                score = self._calculate_score(category, len(category_threats))
                total_score += score
                
                result['threats'].append({
                    'type': category,
                    'severity': severity,
                    'count': len(category_threats),
                    'details': category_threats
                })
        
        # Additional checks
        self._check_advanced_threats(decoded_url, result)
        
        # Calculate final risk
        result['risk_score'] = min(1.0, total_score)
        result['risk_level'] = self._get_risk_level(result['risk_score'])
        result['is_safe'] = len(result['threats']) == 0
        
        return result
    
    def _calculate_severity(self, category: str, count: int) -> str:
        """Calculate threat severity"""
        severity_map = {
            'sql_injection': 'CRITICAL',
            'xss': 'HIGH',
            'command_injection': 'CRITICAL',
            'path_traversal': 'HIGH',
            'ssrf': 'HIGH',
            'ldap_injection': 'MEDIUM',
            'xxe': 'HIGH',
            'header_injection': 'MEDIUM'
        }
        
        base_severity = severity_map.get(category, 'MEDIUM')
        
        if count >= 3:
            return 'CRITICAL'
        elif count >= 2:
            return 'HIGH'
        
        return base_severity
    
    def _calculate_score(self, category: str, count: int) -> float:
        """Calculate threat score"""
        base_scores = {
            'sql_injection': 0.4,
            'xss': 0.3,
            'command_injection': 0.5,
            'path_traversal': 0.3,
            'ssrf': 0.35,
            'ldap_injection': 0.2,
            'xxe': 0.3,
            'header_injection': 0.2
        }
        
        base = base_scores.get(category, 0.2)
        return base * (1 + (count - 1) * 0.3)
    
    def _get_risk_level(self, score: float) -> str:
        """Get risk level from score"""
        if score >= 0.7:
            return 'CRITICAL'
        elif score >= 0.5:
            return 'HIGH'
        elif score >= 0.3:
            return 'MEDIUM'
        elif score > 0:
            return 'LOW'
        return 'SAFE'
    
    def _check_advanced_threats(self, url: str, result: Dict):
        """Check for advanced threats"""
        
        # Check for URL encoding abuse
        if url.count('%') > 5:
            result['threats'].append({
                'type': 'encoding_abuse',
                'severity': 'MEDIUM',
                'count': 1,
                'details': [{'name': 'Excessive URL Encoding'}]
            })
        
        # Check for very long URL
        if len(url) > 2000:
            result['threats'].append({
                'type': 'url_anomaly',
                'severity': 'MEDIUM',
                'count': 1,
                'details': [{'name': f'Extremely Long URL ({len(url)} chars)'}]
            })
        
        # Check for null bytes
        if '\x00' in url or '%00' in url.lower():
            result['threats'].append({
                'type': 'null_byte',
                'severity': 'HIGH',
                'count': 1,
                'details': [{'name': 'Null Byte Injection'}]
            })
        
        # Check for Unicode normalization attacks
        unicode_chars = re.findall(r'[\u0080-\uffff]', url)
        if len(unicode_chars) > 3:
            result['threats'].append({
                'type': 'unicode_abuse',
                'severity': 'MEDIUM',
                'count': len(unicode_chars),
                'details': [{'name': 'Excessive Unicode Characters'}]
            })
        
        # Check for homograph attacks
        homograph_chars = {
            'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c',
            'у': 'y', 'х': 'x', 'і': 'i', 'ј': 'j', 'ѕ': 's'
        }
        for char in url:
            if char in homograph_chars:
                result['threats'].append({
                    'type': 'homograph_attack',
                    'severity': 'HIGH',
                    'count': 1,
                    'details': [{'name': f'Homograph Character: {char} -> {homograph_chars[char]}'}]
                })
                break
    
    def scan_input(self, input_text: str) -> Dict:
        """Scan arbitrary input for threats"""
        return self.scan_url(input_text)
    
    def is_safe(self, url: str) -> bool:
        """Quick safety check"""
        result = self.scan_url(url)
        return result['is_safe']
    
    def get_threat_summary(self, url: str) -> str:
        """Get human-readable threat summary"""
        result = self.scan_url(url)
        
        if result['is_safe']:
            return "No threats detected"
        
        threats = []
        for threat in result['threats']:
            threats.append(f"{threat['type']} ({threat['severity']})")
        
        return f"Threats detected: {', '.join(threats)}"
