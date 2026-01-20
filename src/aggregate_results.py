import json
from pathlib import Path
import numpy as np

def aggregate_results(output_dir):
    path = Path(output_dir)
    json_files = list(path.glob('*.json'))
    
    if not json_files:
        print("No JSON files found.")
        return

    det_evasion = []
    rec_confusion = []
    ssim = []
    lpips = []
    
    for jf in json_files:
        try:
            with open(jf, 'r') as f:
                data = json.load(f)
                
            det_evasion.append(data['attack_metrics']['detection_evasion_success'])
            rec_confusion.append(data['attack_metrics']['recognition_confusion_success'])
            ssim.append(data['perceptual_metrics'].get('ssim', 0))
            val = data['perceptual_metrics'].get('lpips')
            if val is not None:
                lpips.append(val)
        except Exception as e:
            print(f"Skipping {jf.name}: {e}")

    print(f"Aggregated {len(det_evasion)} results:")
    print(f"Detection Evasion: {np.mean(det_evasion):.1%}")
    print(f"Recognition Confusion: {np.mean(rec_confusion):.1%}")
    print(f"Avg SSIM: {np.mean(ssim):.4f}")
    if lpips:
        print(f"Avg LPIPS: {np.mean(lpips):.5f}")

if __name__ == "__main__":
    aggregate_results("output/patch_attention_full/metadata")
