"""
Utility functions for PhishGuard AI
"""

import re
from urllib.parse import urlparse
from typing import Dict, List


def is_valid_url(url: str) -> bool:
    """Check if a string is a valid URL"""
    try:
        result = urlparse(url)
        return all([result.scheme, result.netloc])
    except Exception:
        return False


def normalize_url(url: str) -> str:
    """Normalize URL format"""
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    return url


def extract_domain(url: str) -> str:
    """Extract domain from URL"""
    parsed = urlparse(url)
    return parsed.netloc


def is_ip_address(domain: str) -> bool:
    """Check if domain is an IP address"""
    ip_pattern = r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$'
    return bool(re.match(ip_pattern, domain))


def get_risk_color(risk_level: str) -> str:
    """Get color for risk level"""
    colors = {
        'LOW': '#44ff44',
        'MEDIUM': '#ffaa00',
        'HIGH': '#ff6600',
        'CRITICAL': '#ff0000'
    }
    return colors.get(risk_level, '#888888')


def format_confidence(confidence: float) -> str:
    """Format confidence as percentage"""
    return f"{confidence * 100:.1f}%"
