# Plate Jammer

Adversarial attack tool for evading ALPR (Automatic License Plate Recognition) systems through optimized perturbations designed to be printable for real-world deployment.

## 🎯 Purpose

Generate adversarial noise patterns that prevent ALPR systems from detecting license plates while remaining visually imperceptible to humans. Optimized for **detection evasion** with printable SVG output.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo on sample data (State-wise_OLX/AP)
cd src
python -m platejammer demo

# Generate adversarial attack on specific folder
python -m platejammer generate --input ../../content/data/State-wise_OLX/MH
```

All results are saved by default to `plate jammer/output/`.

## 📋 Features

- **Detection Evasion**: Prevent ALPR from detecting license plate regions
- **SVG Export**: Generate printable vector graphics for physical deployment
- **Black-Box Optimization**: Works without requiring ALPR gradients
- **Printability Constraints**: CMYK color gamut, smoothness penalties
- **Human Imperceptibility**: Maintains visual quality (SSIM, PSNR metrics)

## 🔧 Attack Methods

1. **Pattern Search**: Strategic placement of shapes and textures
2. **Evolutionary Optimization**: Population-based search for optimal perturbations
3. **Adversarial Textures**: Natural-looking degradation patterns

## 📁 Project Structure

```
plate jammer/
├── src/platejammer/          # Main package
│   ├── attacks/              # Attack implementations
│   ├── utils/                # Helper utilities
│   ├── config.py             # Configuration
│   ├── pipeline.py           # Attack pipeline
│   └── alpr_interface.py     # ALPR SDK wrapper
├── tests/                    # Unit tests
├── examples/                 # Example scripts
├── configs/                  # Configuration files
└── output/                   # Generated results
```

## ⚖️ Ethics & Responsible Use

This tool is designed **strictly for adversarial robustness research** and security testing of ALPR systems. Users must:
- Comply with all local laws and regulations
- Use only for authorized security research
- Not deploy for illegal evasion purposes
- Responsibly disclose vulnerabilities found

See [ETHICS.md](ETHICS.md) for detailed guidelines.

## 📚 References

- **PlateShapez**: Baseline perturbation framework
- **ultimateALPR-SDK**: Target ALPR system for testing
