"""Attack implementations package."""

from .base import AdversarialAttack, ATTACK_REGISTRY, register_attack, get_attack
from .pattern_search import PatternSearchAttack
from .gradient_proxy import GradientProxyAttack
from .universal import UniversalAttack
from .patch import PatchAttack

__all__ = [
    "AdversarialAttack",
    "ATTACK_REGISTRY", 
    "register_attack",
    "get_attack",
    "PatternSearchAttack",
    "GradientProxyAttack",
    "UniversalAttack",
    "PatchAttack"
]
