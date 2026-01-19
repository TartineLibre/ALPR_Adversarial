"""Demo script showing detection evasion attack."""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from platejammer import Config, AttackPipeline


def main():
    """Run detection evasion demo."""
    print("=" * 60)
    print("  ALPR Jammer - Detection Evasion Demo")
    print("=" * 60)
    print()
    print("This demo generates adversarial perturbations to prevent")
    print("ALPR systems from detecting license plates.")
    print()
    
    # Create configuration for detection evasion
    config = Config(
        input_dir=Path("../content/data/train"),
        output_dir=Path("output/demo_detection_evasion"),
        alpr_sdk_path=Path("../plate recognition 2/ultimateALPR-SDK"),
        
        attack_mode="detection_evasion",
        attack_method="patternsearch",
        
        perturbation_strength=0.4,
        max_iterations=20,  # Reduce for faster demo
        
        svg_export=True,
        svg_resolution=300,
        
        random_seed=42,
        verbose=True
    )
    
    print("Configuration:")
    print(f"  Input: {config.input_dir}")
    print(f"  Output: {config.output_dir}")
    print(f"  Attack method: {config.attack_method}")
    print(f"  Iterations: {config.max_iterations}")
    print(f"  SVG export: {config.svg_export}")
    print()
    
    # Run attack pipeline
    pipeline = AttackPipeline(config)
    summary = pipeline.run()
    
    # Display results
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)
    print(f"  Images processed: {summary['total_images']}")
    print(f"  Detection evasion rate: {summary['detection_evasion_rate']:.1%}")
    print(f"  Avg confidence reduction: {summary['avg_confidence_reduction']:.3f}")
    print(f"  Visual quality (SSIM): {summary['avg_ssim']:.3f}")
    print(f"  Visual quality (PSNR): {summary['avg_psnr']:.1f} dB")
    print()
    print("✅ Demo complete!")
    print(f"📁 View results in: {config.output_dir}/")
    print(f"🖼️  Perturbed images: {config.output_dir}/images/")
    print(f"📄 Printable SVGs: {config.output_dir}/printable/")
    print()


if __name__ == "__main__":
    main()
