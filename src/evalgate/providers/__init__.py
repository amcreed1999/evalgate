"""Provider adapters. Import the factory rather than a concrete SDK."""

from evalgate.providers.base import Provider, build_provider

__all__ = ["Provider", "build_provider"]
