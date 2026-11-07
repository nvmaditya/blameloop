"""Exception hierarchy shared across the package."""


class RagrtError(Exception):
    """Base class for all errors raised deliberately by ragrt."""


class ConfigError(RagrtError):
    """The configuration files or overrides are missing or invalid."""
