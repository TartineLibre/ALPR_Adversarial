import torch
from PIL import Image
from platejammer.config import Config
from platejammer.attacks.gradient_proxy import GradientProxyAttack
import traceback

def test_attack():
    print("Testing GradientProxyAttack...")
    
    # Mock config
    config = Config(
        attack_method="gradient_proxy",
        perturbation_strength=0.1,
        max_iterations=2,
        surrogate_path="models/surrogate_best.pt",
        verbose=True
    )
    
    try:
        # Instantiate
        print("Instantiating attack...")
        attack = GradientProxyAttack(config=config)
        print("Attack instantiated.")
        
        # Test generation
        print("Generating perturbation...")
        img = Image.new("RGB", (200, 100), color=(255, 255, 255))
        perturbed = attack.generate_perturbation(img)
        print("Perturbation generated successfully.")
        
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    test_attack()
