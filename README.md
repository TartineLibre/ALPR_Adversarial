# Plate Jammer

Plate Jammer is an experimental tool designed for research into the adversarial robustness of Automatic License Plate Recognition (ALPR) systems. It generates optimized perturbations and patches that are physically printable and designed to disrupt both detection and character recognition logic.

## Purpose

The primary goal is the generation of specialized noise patterns that evade commercial ALPR systems. These attacks are optimized to be visually subtle while maintaining a high success rate against neural network-based detectors and OCR engines.

## Quick Start

### Installation
Dependencies can be installed via the requirements file:
```bash
pip install -r requirements.txt
```

### Basic Usage
The framework can be executed from the src directory.

Run a demonstration on sample data:
```bash
cd src
python -m platejammer demo
```

Process a custom target directory:
```bash
python -m platejammer generate --input ../../content/data/State-wise_OLX/MH
```
Results are exported by default to the output directory.

## Core Capabilities

The current implementation includes the following features:

Detection Evasion and Recognition Confusion: Dual-objective optimization to either hide the plate region entirely or corrupt the OCR results for specific characters.

Stealth Patch Attack (v4): The state-of-the-art configuration within this toolkit. It uses a combination of semi-transparent geometric primitives and high-frequency adversarial noise with an LPIPS distance constraint under 0.001.

Ensemble Optimization: The system averages gradients across ResNet and VGG surrogate backbones to improve black-box transferability to commercial engines.

Attention Guidance: Identifies and targets character-critical regions using GradCAM heatmaps to maximize the impact of limited noise budgets.

Printable Asset Export: High-resolution vector output (SVG) for the production of physical stickers.

## Available Attack Methods

1. Patch Attack: Differentiable shape and noise optimization. This is the primary method for high-fidelity evasion.
2. Universal Adversarial Perturbations (UAP): Generation of static patterns applicable across large datasets.
3. Evolutionary Search: A gradient-free approach used for optimizing complex textures and patterns.
4. Attention Targeting: Specifically focuses perturbations on the most critical OCR features identified by the surrogates.

## Project Layout

plate jammer/
- src/platejammer/      : Main implementation and logic
- models/               : Weights for surrogate networks
- documentation/        : Technical specifications and examples
- configs/              : Attack parameter definitions
- tests/                : Basic verification suite

## Ethics and Legal Notice

This software is developed strictly for academic and security research purposes. Any use of this tool must comply with local laws and regulations. The authors do not endorse the use of this software for illegal activities or the evasion of legitimate law enforcement systems.

## Resources and References

Dataset:
https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset?resource=download

ALPR Testing (ultimateALPR-SDK):
https://github.com/DoubangoTelecom/ultimateALPR-SDK/blob/master/samples/python/recognizer/README.md

PlateShapez: Original research framework for plate perturbations.
