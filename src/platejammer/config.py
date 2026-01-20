"""Configuration management for Plate Jammer."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List
import yaml
import os


def get_project_root() -> Path:
    """Get the root directory of the project."""
    # Current file is at src/platejammer/config.py
    return Path(__file__).parent.parent.parent.absolute()


@dataclass
class Config:
    """Main configuration for adversarial attack generation.
    
    Attributes:
        input_dir: Directory containing input images
        output_dir: Directory for output (images, SVG, metadata)
        alpr_sdk_path: Path to ultimateALPR-SDK
        
        attack_mode: Attack strategy ("detection_evasion", "recognition_confusion", "hybrid")
        attack_method: Method to use ("pattern_search", "evolutionary", "texture")
        
        # Perturbation parameters
        perturbation_strength: Overall strength of perturbations (0.0-1.0)
        max_iterations: Maximum optimization iterations
        population_size: Population size for evolutionary methods
        
        # Printability constraints
        color_gamut: Color space for printability ("cmyk", "rgb")
        smoothness_weight: Weight for smoothness penalty (0.0-1.0)
        svg_export: Whether to export as SVG
        svg_resolution: DPI for SVG export
        
        # Evaluation
        eval_metrics: List of metrics to compute ("ssim", "psnr", "lpips")
        target_detection_rate: Target ALPR detection rate (lower is better)
        
        # Misc
        random_seed: Random seed for reproducibility
        verbose: Enable verbose logging
    """
    
    # Paths
    input_dir: Path = get_project_root().parent / "content/data/State-wise_OLX/AP"
    output_dir: Path = get_project_root() / "output"
    alpr_sdk_path: Path = get_project_root().parent / "plate recognition 2/ultimateALPR-SDK"
    
    # Attack configuration
    attack_mode: str = "detection_evasion"
    attack_method: str = "patternsearch"  # Options: patternsearch, evolutionary, gradient_proxy
    
    # Perturbation parameters
    perturbation_strength: float = 0.3
    max_iterations: int = 30
    population_size: int = 20
    
    # Patch Attack Parameters
    patch_count: int = 8
    patch_size: float = 0.15  # Proportion of plate size (0.1 = 10%)
    
    # Surrogate Model Ensemble
    surrogates: List[Dict[str, str]] = field(default_factory=lambda: [
        {"path": "models/surrogate_best.pt", "backbone": "resnet18"},
        {"path": "models/surrogate_resnet50.pt", "backbone": "resnet50"}
    ])
    surrogate_path: Path = Path("models/surrogate_best.pt") # Legacy support
    uap_path: Path = Path("models/uap_pattern.pt")
    
    # Printability
    color_gamut: str = "cmyk"
    smoothness_weight: float = 0.5
    svg_export: bool = True
    svg_resolution: int = 300
    
    # Evaluation
    eval_metrics: List[str] = field(default_factory=lambda: ["ssim", "psnr", "lpips"])
    target_detection_rate: float = 0.2  # Target <20% detection
    
    # Misc
    random_seed: int = 42
    verbose: bool = True
    
    def __post_init__(self):
        """Resolve paths after initialization."""
        root = get_project_root()
        
        # Path fields
        for field_name in ["input_dir", "output_dir", "alpr_sdk_path", "uap_path"]:
            p = Path(getattr(self, field_name))
            if not p.is_absolute():
                setattr(self, field_name, root / p)
                
        # Ensemble paths
        for surrogate in self.surrogates:
            p = Path(surrogate["path"])
            if not p.is_absolute():
                surrogate["path"] = str(root / p)
    
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        
        # Resolve paths relative to project root if they are strings
        project_root = get_project_root()
        for key in ["input_dir", "output_dir", "alpr_sdk_path"]:
            if key in data:
                p = Path(data[key])
                if not p.is_absolute():
                    data[key] = project_root / p
                else:
                    data[key] = p
        
        # Resolve ensemble surrogate paths
        if "surrogates" in data:
            for surrogate in data["surrogates"]:
                p = Path(surrogate["path"])
                if not p.is_absolute():
                    surrogate["path"] = str(project_root / p)
        
        return cls(**data)
    
    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        data = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in self.__dict__.items()
        }
        
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            k: str(v) if isinstance(v, Path) else v
            for k, v in self.__dict__.items()
        }
