"""Plate Jammer - Adversarial ALPR Evasion Tool

This package provides tools for generating adversarial perturbations
to evade ALPR (Automatic License Plate Recognition) systems.
"""

__version__ = "0.1.0"
__author__ = "ESILV Computer Vision Research"

from .config import Config
from .pipeline import AttackPipeline

__all__ = ["Config", "AttackPipeline"]
