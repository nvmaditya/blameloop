"""ragrt — automated red-teaming of Retrieval-Augmented Generation pipelines."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ragrt")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
