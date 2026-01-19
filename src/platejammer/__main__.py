"""CLI interface for Plate Jammer."""

import argparse
import sys
import os
from pathlib import Path

# Disable CUDA globally to avoid conflict with ultimateALPR-SDK (OpenCL/GPGPU)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import warnings
# Suppress torchvision warnings from third-party libraries like LPIPS
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.models._utils")

from .config import Config
from .pipeline import AttackPipeline


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Plate Jammer - Adversarial ALPR Evasion Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run demo on sample data
  python -m platejammer demo
  
  # Generate attacks with default config
  python -m platejammer generate --input ../content/data/train
  
  # Use custom configuration
  python -m platejammer generate --config configs/detection_evasion.yaml
  
  # Evaluate attack effectiveness
  python -m platejammer evaluate --input output/images
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run demo on sample data")
    demo_parser.add_argument(
        "--output",
        type=str,
        help="Output directory (default: project root / output)"
    )
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate adversarial attacks")
    gen_parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory with images"
    )
    gen_parser.add_argument(
        "--output",
        type=str,
        help="Output directory (default: project root / output)"
    )
    gen_parser.add_argument(
        "--config",
        type=str,
        help="Path to config YAML file"
    )
    gen_parser.add_argument(
        "--attack-method",
        type=str,
        choices=["patternsearch", "evolutionary", "texture", "gradient_proxy"],
        default="patternsearch",
        help="Attack method to use"
    )
    gen_parser.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="Number of optimization iterations"
    )
    gen_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    gen_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Handle commands
    if args.command == "demo":
        run_demo(args)
    elif args.command == "generate":
        run_generate(args)
    else:
        parser.print_help()


def run_demo(args):
    """Run demo."""
    print("🎬 Running Plate Jammer Demo\n")
    
    # Create demo config
    config = Config(
        input_dir=Config().input_dir,  # Use default
        attack_method="patternsearch",
        max_iterations=10,  # Fewer iterations for demo
        svg_export=True,
        verbose=True
    )
    
    if args.output:
        config.output_dir = Path(args.output)
        if not config.output_dir.is_absolute():
            from .config import get_project_root
            config.output_dir = get_project_root() / config.output_dir
    
    # Run pipeline
    pipeline = AttackPipeline(config)
    summary = pipeline.run()
    
    print("\n📊 Demo Results:")
    print(f"  Detection evasion rate: {summary['detection_evasion_rate']:.1%}")
    if 'avg_lpips' in summary:
        print(f"  Visual quality (LPIPS): {summary['avg_lpips']:.4f}")
    else:
        print(f"  Visual quality (SSIM): {summary['avg_ssim']:.3f}")
    print(f"\n  Output saved to: {config.output_dir}/")


def run_generate(args):
    """Run attack generation."""
    print("⚡ Generating Adversarial Attacks\n", flush=True)
    
    # Load or create config
    if args.config:
        config = Config.from_yaml(args.config)
        # Override with CLI args if provided
        if args.input:
            config.input_dir = Path(args.input)
        if args.output:
            config.output_dir = Path(args.output)
    else:
        config = Config(
            attack_method=args.attack_method,
            max_iterations=args.iterations,
            random_seed=args.seed,
            svg_export=True,
            verbose=args.verbose
        )
        if args.input:
            config.input_dir = Path(args.input)
        if args.output:
            config.output_dir = Path(args.output)
            
    # Resolve paths to absolute
    config.input_dir = config.input_dir.resolve()
    config.output_dir = config.output_dir.resolve()
    
    # Run pipeline
    try:
        pipeline = AttackPipeline(config)
        summary = pipeline.run()
    except Exception as e:
        print(f"\n❌ Pipeline crashed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
