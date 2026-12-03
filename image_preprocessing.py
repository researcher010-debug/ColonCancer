import os
import cv2
from pathlib import Path
from tqdm import tqdm

SOURCE_DIR = Path("Data/source")
OUTPUT_DIR = Path("Data/preprocessed")
IMAGE_SIZE = (224, 224)
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BILATERAL_DIAMETER = 9
SIGMA_COLOR = 75
SIGMA_SPACE = 75

def apply_3d_bilateral_filter(image):
    return cv2.bilateralFilter(image, d=BILATERAL_DIAMETER, sigmaColor=SIGMA_COLOR, sigmaSpace=SIGMA_SPACE)

def preprocess_image(image_path, output_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return False
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = apply_3d_bilateral_filter(image)
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(output_path), image)

def preprocess_dataset(source_dir=SOURCE_DIR, output_dir=OUTPUT_DIR):
    if not source_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {source_dir}")
    image_paths = [path for path in source_dir.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS]
    if not image_paths:
        raise ValueError(f"No supported images found in {source_dir}")
    successful, failed = 0, []
    for image_path in tqdm(image_paths, desc="Preprocessing images"):
        relative_path = image_path.relative_to(source_dir)
        output_path = output_dir / relative_path.with_suffix(".png")
        if preprocess_image(image_path, output_path):
            successful += 1
        else:
            failed.append(str(image_path))
    print(f"Successfully processed: {successful}")
    print(f"Failed images: {len(failed)}")
    if failed:
        print("Failed files:", failed)
    return successful

if __name__ == "__main__":
    preprocess_dataset()