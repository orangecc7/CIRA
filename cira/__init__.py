"""CIRA: encoder-side Global Selection Hijacking and Hidden-Evidence Preservation."""

__version__ = "0.2.0"

from .attack import CIRAAttacker, CIRAConfig

__all__ = ["CIRAAttacker", "CIRAConfig"]
