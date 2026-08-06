"""
PhishGuard AI - Security Module
================================
Comprehensive security features:
- JWT Authentication
- Rate Limiting
- Input Validation & Sanitization
- API Key Authentication
- Security Headers
- Audit Logging
"""

import os
import re
import time
import hashlib
import secrets
import logging
from datetime import datetime, timedelta
from functools import wraps
from typing import Dict, Optional, Tuple

from flask import request, jsonify, g
import jwt
from urllib.parse import urlparse


# ============================================================================
# Configuration
# ============================================================================

class SecurityConfig:
    """Security configuration"""
    
    # JWT Settings
    JWT_SECRET = os.environ.get('JWT_SECRET', secrets.token_hex(32))
    JWT_ALGORITHM = 'HS256'
    JWT_EXPIRY_HOURS = 24
    JWT_REFRESH_EXPIRY_DAYS = 30
    
    # Rate Limiting
    RATE_LIMIT_WINDOW = 60  # seconds
    RATE_LIMIT_MAX_REQUESTS = 30  # per window
    RATE_LIMIT_ANALYZE_MAX = 10  # analysis requests per window
    
    # Input Validation
    MAX_URL_LENGTH = 2048
    MIN_URL_LENGTH = 5
    ALLOWED_SCHEMES = ['http://', 'https://']
    
    # API Key
    API_KEY_HEADER = 'X-API-Key'
    API_KEY_ENABLED = True
    
    # Security Headers
    SECURITY_HEADERS = {
        'X-Content-Type-Options': 'nosniff',
        'X-Frame-Options': 'DENY',
        'X-XSS-Protection': '1; mode=block',
        'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
        'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'",
        'Referrer-Policy': 'strict-origin-when-cross-origin',
        'Permissions-Policy': 'camera=(), microphone=(), geolocation=()'
    }


# ============================================================================
# Rate Limiter
# ============================================================================

class RateLimiter:
    """In-memory rate limiter using sliding window"""
    
    def __init__(self):
        self.requests: Dict[str, list] = {}
    
    def _get_client_id(self) -> str:
        """Get unique client identifier"""
        # Use API key if available, else IP
        api_key = request.headers.get(SecurityConfig.API_KEY_HEADER)
        if api_key:
            return f"api:{hashlib.sha256(api_key.encode()).hexdigest()[:16]}"
        
        # Use JWT user ID if available
        user_id = getattr(g, 'user_id', None)
        if user_id:
            return f"user:{user_id}"
        
        # Fall back to IP
        return f"ip:{request.remote_addr}"
    
    def is_rate_limited(self, endpoint: str = 'default') -> Tuple[bool, Dict]:
        """
        Check if request should be rate limited.
        Returns (is_limited, info_dict)
        """
        client_id = self._get_client_id()
        key = f"{client_id}:{endpoint}"
        now = time.time()
        
        # Clean old entries
        if key in self.requests:
            self.requests[key] = [t for t in self.requests[key] 
                                  if now - t < SecurityConfig.RATE_LIMIT_WINDOW]
        else:
            self.requests[key] = []
        
        # Determine limit based on endpoint
        if endpoint == 'analyze':
            max_requests = SecurityConfig.RATE_LIMIT_ANALYZE_MAX
        else:
            max_requests = SecurityConfig.RATE_LIMIT_MAX_REQUESTS
        
        # Check limit
        current_count = len(self.requests[key])
        
        if current_count >= max_requests:
            oldest = self.requests[key][0] if self.requests[key] else now
            retry_after = int(SecurityConfig.RATE_LIMIT_WINDOW - (now - oldest)) + 1
            return True, {
                'limit': max_requests,
                'remaining': 0,
                'reset': int(oldest + SecurityConfig.RATE_LIMIT_WINDOW),
                'retry_after': retry_after
            }
        
        # Record request
        self.requests[key].append(now)
        
        return False, {
            'limit': max_requests,
            'remaining': max_requests - current_count - 1,
            'reset': int(now + SecurityConfig.RATE_LIMIT_WINDOW)
        }
    
    def get_rate_limit_headers(self, info: Dict) -> Dict[str, str]:
        """Get rate limit response headers"""
        return {
            'X-RateLimit-Limit': str(info['limit']),
            'X-RateLimit-Remaining': str(info['remaining']),
            'X-RateLimit-Reset': str(info['reset'])
        }


# Global rate limiter instance
rate_limiter = RateLimiter()


# ============================================================================
# JWT Authentication
# ============================================================================

class JWTManager:
    """JWT token management"""
    
    @staticmethod
    def generate_tokens(user_id: str, email: str = None) -> Dict[str, str]:
        """Generate access and refresh tokens"""
        now = datetime.utcnow()
        
        # Access token
        access_payload = {
            'user_id': user_id,
            'email': email,
            'type': 'access',
            'iat': now,
            'exp': now + timedelta(hours=SecurityConfig.JWT_EXPIRY_HOURS)
        }
        access_token = jwt.encode(
            access_payload,
            SecurityConfig.JWT_SECRET,
            algorithm=SecurityConfig.JWT_ALGORITHM
        )
        
        # Refresh token
        refresh_payload = {
            'user_id': user_id,
            'type': 'refresh',
            'iat': now,
            'exp': now + timedelta(days=SecurityConfig.JWT_REFRESH_EXPIRY_DAYS),
            'jti': secrets.token_hex(16)
        }
        refresh_token = jwt.encode(
            refresh_payload,
            SecurityConfig.JWT_SECRET,
            algorithm=SecurityConfig.JWT_ALGORITHM
        )
        
        return {
            'access_token': access_token,
            'refresh_token': refresh_token,
            'token_type': 'Bearer',
            'expires_in': SecurityConfig.JWT_EXPIRY_HOURS * 3600
        }
    
    @staticmethod
    def verify_token(token: str, token_type: str = 'access') -> Optional[Dict]:
        """Verify and decode a JWT token"""
        try:
            payload = jwt.decode(
                token,
                SecurityConfig.JWT_SECRET,
                algorithms=[SecurityConfig.JWT_ALGORITHM]
            )
            
            # Check token type
            if payload.get('type') != token_type:
                return None
            
            # Check expiration
            exp = payload.get('exp')
            if exp and datetime.utcnow() > datetime.utcfromtimestamp(exp):
                return None
            
            return payload
            
        except jwt.ExpiredSignatureError:
            return None
        except jwt.InvalidTokenError:
            return None
    
    @staticmethod
    def refresh_access_token(refresh_token: str) -> Optional[Dict[str, str]]:
        """Generate new access token from refresh token"""
        payload = JWTManager.verify_token(refresh_token, token_type='refresh')
        if not payload:
            return None
        
        return JWTManager.generate_tokens(
            user_id=payload['user_id'],
            email=payload.get('email')
        )


# Global JWT manager instance
jwt_manager = JWTManager()


# ============================================================================
# Input Validation & Sanitization
# ============================================================================

class InputValidator:
    """URL and input validation"""
    
    # Suspicious patterns in URLs
    SUSPICIOUS_PATTERNS = [
        r'javascript:',
        r'data:',
        r'vbscript:',
        r'file:',
        r'ftp:',
    ]
    
    @staticmethod
    def validate_url(url: str) -> Tuple[bool, str, Optional[str]]:
        """
        Validate and sanitize URL input.
        Returns (is_valid, sanitized_url, error_message)
        """
        if not url:
            return False, '', 'URL is required'
        
        # Strip whitespace
        url = url.strip()
        
        # Check length
        if len(url) > SecurityConfig.MAX_URL_LENGTH:
            return False, '', f'URL exceeds maximum length of {SecurityConfig.MAX_URL_LENGTH} characters'
        
        if len(url) < SecurityConfig.MIN_URL_LENGTH:
            return False, '', f'URL must be at least {SecurityConfig.MIN_URL_LENGTH} characters'
        
        # Check for dangerous schemes
        url_lower = url.lower()
        for pattern in SecurityConfig.ALLOWED_SCHEMES:
            if url_lower.startswith(pattern):
                break
        else:
            # No allowed scheme found - try to add http://
            if not '://' in url:
                url = 'http://' + url
            else:
                return False, '', 'Only HTTP and HTTPS URLs are allowed'
        
        # Check for malicious patterns
        for pattern in InputValidator.SUSPICIOUS_PATTERNS:
            if re.search(pattern, url_lower):
                return False, '', f'URL contains forbidden scheme: {pattern}'
        
        # Parse and validate
        try:
            parsed = urlparse(url)
            if not parsed.netloc:
                return False, '', 'Invalid URL: no domain specified'
            
            # Check for IP addresses (optional - can be blocked)
            if re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$', parsed.netloc):
                # Allow but flag as suspicious
                pass
            
            # Sanitize: remove any control characters
            url = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', url)
            
            return True, url, None
            
        except Exception as e:
            return False, '', f'Invalid URL format: {str(e)}'
    
    @staticmethod
    def sanitize_output(data: dict) -> dict:
        """Sanitize output data to prevent XSS"""
        if isinstance(data, dict):
            return {k: InputValidator.sanitize_output(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [InputValidator.sanitize_output(item) for item in data]
        elif isinstance(data, str):
            # Basic HTML entity encoding
            return data.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        return data
    
    @staticmethod
    def validate_api_key(api_key: str) -> bool:
        """Validate API key format"""
        if not api_key:
            return False
        
        # Check length (API keys should be 32-64 chars)
        if len(api_key) < 32 or len(api_key) > 128:
            return False
        
        # Check format (hex string)
        if not re.match(r'^[a-fA-F0-9]+$', api_key):
            return False
        
        return True


# ============================================================================
# API Key Management
# ============================================================================

class APIKeyManager:
    """API key generation and validation"""
    
    def __init__(self):
        self.keys: Dict[str, Dict] = {}
        self._load_or_generate_keys()
    
    def _load_or_generate_keys(self):
        """Load existing keys or generate new ones"""
        keys_file = os.path.join('data', 'api_keys.json')
        
        if os.path.exists(keys_file):
            try:
                import json
                with open(keys_file, 'r') as f:
                    self.keys = json.load(f)
                return
            except Exception:
                pass
        
        # Generate a default API key
        default_key = secrets.token_hex(32)
        self.keys[default_key] = {
            'name': 'Default API Key',
            'created': datetime.utcnow().isoformat(),
            'active': True,
            'rate_limit': SecurityConfig.RATE_LIMIT_MAX_REQUESTS
        }
        
        # Save keys
        self._save_keys()
        
        print(f"\n{'='*60}")
        print(f"Generated API Key: {default_key}")
        print(f"Store this key securely - it won't be shown again!")
        print(f"{'='*60}\n")
    
    def _save_keys(self):
        """Save API keys to file"""
        keys_file = os.path.join('data', 'api_keys.json')
        os.makedirs(os.path.dirname(keys_file), exist_ok=True)
        
        import json
        with open(keys_file, 'w') as f:
            json.dump(self.keys, f, indent=2)
    
    def validate_key(self, api_key: str) -> Tuple[bool, Optional[Dict]]:
        """Validate an API key"""
        if not api_key:
            return False, None
        
        key_info = self.keys.get(api_key)
        if not key_info:
            return False, None
        
        if not key_info.get('active', False):
            return False, None
        
        return True, key_info
    
    def generate_key(self, name: str) -> str:
        """Generate a new API key"""
        key = secrets.token_hex(32)
        self.keys[key] = {
            'name': name,
            'created': datetime.utcnow().isoformat(),
            'active': True,
            'rate_limit': SecurityConfig.RATE_LIMIT_MAX_REQUESTS
        }
        self._save_keys()
        return key
    
    def revoke_key(self, api_key: str) -> bool:
        """Revoke an API key"""
        if api_key in self.keys:
            self.keys[api_key]['active'] = False
            self._save_keys()
            return True
        return False


# Global API key manager instance
api_key_manager = APIKeyManager()


# ============================================================================
# Audit Logger
# ============================================================================

class AuditLogger:
    """Security audit logging"""
    
    def __init__(self):
        self.logger = logging.getLogger('phishguard.audit')
        self.logger.setLevel(logging.INFO)
        
        # Create logs directory
        log_dir = os.path.join('logs', 'audit')
        os.makedirs(log_dir, exist_ok=True)
        
        # File handler
        log_file = os.path.join(log_dir, f'audit_{datetime.now().strftime("%Y%m%d")}.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def log_request(self, endpoint: str, method: str, status_code: int,
                    client_ip: str, user_id: str = None, details: dict = None):
        """Log an API request"""
        log_entry = {
            'endpoint': endpoint,
            'method': method,
            'status': status_code,
            'client_ip': client_ip,
            'user_id': user_id,
            'timestamp': datetime.utcnow().isoformat(),
            'details': details or {}
        }
        
        self.logger.info(f"{method} {endpoint} | {status_code} | {client_ip} | user={user_id}")
    
    def log_security_event(self, event_type: str, details: dict, severity: str = 'WARNING'):
        """Log a security event"""
        log_entry = {
            'event_type': event_type,
            'severity': severity,
            'timestamp': datetime.utcnow().isoformat(),
            'details': details
        }
        
        if severity == 'CRITICAL':
            self.logger.critical(f"SECURITY: {event_type} | {details}")
        elif severity == 'ERROR':
            self.logger.error(f"SECURITY: {event_type} | {details}")
        else:
            self.logger.warning(f"SECURITY: {event_type} | {details}")
    
    def log_analysis(self, url: str, verdict: str, confidence: float,
                     client_ip: str, user_id: str = None):
        """Log a URL analysis"""
        self.logger.info(
            f"ANALYSIS | url={url[:100]} | verdict={verdict} | "
            f"confidence={confidence:.2f} | client={client_ip} | user={user_id}"
        )


# Global audit logger instance
audit_logger = AuditLogger()


# ============================================================================
# Security Middleware Functions
# ============================================================================

def require_auth(f):
    """Decorator to require JWT authentication"""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        auth_header = request.headers.get('Authorization')
        
        if auth_header and auth_header.startswith('Bearer '):
            token = auth_header.split(' ')[1]
        
        if not token:
            return jsonify({'error': 'Authentication required', 'code': 'AUTH_REQUIRED'}), 401
        
        payload = jwt_manager.verify_token(token)
        if not payload:
            return jsonify({'error': 'Invalid or expired token', 'code': 'INVALID_TOKEN'}), 401
        
        # Set user context
        g.user_id = payload['user_id']
        g.user_email = payload.get('email')
        
        return f(*args, **kwargs)
    return decorated


def require_api_key(f):
    """Decorator to require API key authentication"""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not SecurityConfig.API_KEY_ENABLED:
            return f(*args, **kwargs)
        
        api_key = request.headers.get(SecurityConfig.API_KEY_HEADER)
        
        if not api_key:
            return jsonify({'error': 'API key required', 'code': 'API_KEY_REQUIRED'}), 401
        
        valid, key_info = api_key_manager.validate_key(api_key)
        if not valid:
            audit_logger.log_security_event(
                'invalid_api_key',
                {'key_prefix': api_key[:8] + '...', 'ip': request.remote_addr},
                'WARNING'
            )
            return jsonify({'error': 'Invalid API key', 'code': 'INVALID_API_KEY'}), 401
        
        g.api_key_info = key_info
        return f(*args, **kwargs)
    return decorated


def rate_limit(f):
    """Decorator to apply rate limiting"""
    @wraps(f)
    def decorated(*args, **kwargs):
        endpoint = request.endpoint or 'default'
        is_limited, info = rate_limiter.is_rate_limited(endpoint)
        
        # Add rate limit headers to response
        headers = rate_limiter.get_rate_limit_headers(info)
        
        if is_limited:
            audit_logger.log_security_event(
                'rate_limit_exceeded',
                {
                    'client': rate_limiter._get_client_id(),
                    'endpoint': endpoint,
                    'ip': request.remote_addr
                },
                'WARNING'
            )
            response = jsonify({
                'error': 'Rate limit exceeded',
                'code': 'RATE_LIMITED',
                'retry_after': info['retry_after']
            })
            response.status_code = 429
            for key, value in headers.items():
                response.headers[key] = value
            return response
        
        # Store headers to add later
        g.rate_limit_headers = headers
        
        return f(*args, **kwargs)
    return decorated


def validate_url_input(f):
    """Decorator to validate URL input"""
    @wraps(f)
    def decorated(*args, **kwargs):
        data = request.get_json()
        if not data or 'url' not in data:
            return jsonify({'error': 'URL is required', 'code': 'MISSING_URL'}), 400
        
        is_valid, sanitized_url, error = InputValidator.validate_url(data['url'])
        
        if not is_valid:
            audit_logger.log_security_event(
                'invalid_url_input',
                {'url': data['url'][:100], 'error': error, 'ip': request.remote_addr},
                'INFO'
            )
            return jsonify({'error': error, 'code': 'INVALID_URL'}), 400
        
        # Replace with sanitized URL
        data['url'] = sanitized_url
        g.validated_data = data
        
        return f(*args, **kwargs)
    return decorated


def add_security_headers(f):
    """Decorator to add security headers to response"""
    @wraps(f)
    def decorated(*args, **kwargs):
        result = f(*args, **kwargs)
        
        # Handle tuple response (response, status_code)
        if isinstance(result, tuple):
            response, status_code = result
        else:
            response = result
            status_code = 200
        
        # Only add headers if response is a Flask Response object (has headers attr)
        if hasattr(response, 'headers'):
            # Add security headers
            for header, value in SecurityConfig.SECURITY_HEADERS.items():
                response.headers[header] = value
            
            # Add rate limit headers if available
            if hasattr(g, 'rate_limit_headers'):
                for key, value in g.rate_limit_headers.items():
                    response.headers[key] = value
        
        if isinstance(result, tuple):
            return response, status_code
        return response
    return decorated


def log_request(f):
    """Decorator to log API requests"""
    @wraps(f)
    def decorated(*args, **kwargs):
        start_time = time.time()
        
        result = f(*args, **kwargs)
        
        # Handle tuple response (response, status_code)
        if isinstance(result, tuple):
            response, status_code = result
        else:
            response = result
            status_code = 200
        
        # Log request
        duration = time.time() - start_time
        audit_logger.log_request(
            endpoint=request.endpoint,
            method=request.method,
            status_code=status_code,
            client_ip=request.remote_addr,
            user_id=getattr(g, 'user_id', None),
            details={'duration': f'{duration:.3f}s'}
        )
        
        if isinstance(result, tuple):
            return response, status_code
        return response
    return decorated
