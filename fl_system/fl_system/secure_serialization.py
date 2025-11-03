"""Module level secure serialization utilities."""

from .utils import SecureSerializer

# Create module-level secure serialization instance
secure_serialization = SecureSerializer(secret_key=b'default_key')