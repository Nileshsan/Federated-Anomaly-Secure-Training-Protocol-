"""Authentication utilities for secure client-server communication."""
import os
import hmac
import hashlib
import secrets
import time
from typing import Tuple, Optional

class ClientAuthenticator:
    """Handles secure client authentication and session management."""
    
    def __init__(self, secret_key: bytes):
        """Initialize with server's secret key."""
        self.secret_key = secret_key
        self.challenges = {}  # client_id -> (nonce, timestamp)
        self.sessions = {}    # client_id -> (session_key, expiry)
        self.SESSION_DURATION = 3600  # 1 hour
        
    def generate_challenge(self, client_id: str) -> bytes:
        """Generate a challenge for client authentication."""
        nonce = secrets.token_bytes(32)
        timestamp = int(time.time())
        self.challenges[client_id] = (nonce, timestamp)
        return nonce
        
    def verify_challenge_response(self, client_id: str, response: bytes) -> bool:
        """Verify client's response to challenge."""
        if client_id not in self.challenges:
            return False
            
        nonce, timestamp = self.challenges[client_id]
        # Check if challenge has expired (5 minute window)
        if time.time() - timestamp > 300:
            del self.challenges[client_id]
            return False
            
        # Verify HMAC
        expected = hmac.new(self.secret_key, nonce, hashlib.sha256).digest()
        result = hmac.compare_digest(response, expected)
        
        # Clean up
        del self.challenges[client_id]
        return result
        
    def create_session(self, client_id: str) -> bytes:
        """Create a new session for authenticated client."""
        session_key = secrets.token_bytes(32)
        expiry = time.time() + self.SESSION_DURATION
        self.sessions[client_id] = (session_key, expiry)
        return session_key
        
    def verify_session(self, client_id: str, session_key: bytes) -> bool:
        """Verify a client's session."""
        if client_id not in self.sessions:
            return False
            
        stored_key, expiry = self.sessions[client_id]
        if time.time() > expiry:
            del self.sessions[client_id]
            return False
            
        return hmac.compare_digest(session_key, stored_key)
        
    def refresh_session(self, client_id: str) -> Optional[bytes]:
        """Refresh a client's session if valid."""
        if client_id in self.sessions:
            _, expiry = self.sessions[client_id]
            if time.time() <= expiry:
                return self.create_session(client_id)
        return None
        
    def invalidate_session(self, client_id: str):
        """Invalidate a client's session."""
        if client_id in self.sessions:
            del self.sessions[client_id]