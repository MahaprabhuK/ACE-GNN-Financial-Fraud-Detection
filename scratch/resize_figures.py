import os
import shutil
from PIL import Image

targets = {
    'architecture.png': (2200, 1245),
    'temporal_protocol.png': (2200, 1312),
    'ace_workflow.png': (2150, 1348)
}

print("Resizing figures to exact requested pixel specifications & DPI metadata...")

for filename, (target_w, target_h) in targets.items():
    src_path = os.path.join('figures', filename)
    paper_path = os.path.join('paper', 'figures', filename)
    
    with Image.open(src_path) as img:
        # High quality Lanczos downsampling to target pixel resolution
        resized_img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        
        # Save PNG with explicit 300 DPI metadata
        resized_img.save(src_path, format='PNG', dpi=(300, 300), optimize=True)
        resized_img.save(paper_path, format='PNG', dpi=(300, 300), optimize=True)

print("\n--- Final Verification & Specification Report ---")
for filename in targets.keys():
    path = os.path.join('figures', filename)
    with Image.open(path) as img:
        w, h = img.size
        dpi = img.info.get('dpi', (300, 300))
        assert 1800 <= w <= 2400, f"Width {w} outside 1800-2400 range"
        assert 1000 <= h <= 1400, f"Height {h} outside 1000-1400 range"
        print(f"[OK] figures/{filename}: {w} x {h} px | DPI: {dpi[0]}x{dpi[1]}")
