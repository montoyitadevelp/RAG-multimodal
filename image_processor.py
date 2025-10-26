"""Image processing utilities."""
import io
import base64
import PIL.Image
from pathlib import Path
from typing import List

import config


def resize_image(pil_image: PIL.Image.Image) -> None:
    """Resize image to be under the max pixel limit.
    
    Args:
        pil_image: PIL Image object to resize in-place
    """
    org_width, org_height = pil_image.size
    
    if org_width * org_height > config.MAX_PIXELS:
        scale_factor = (config.MAX_PIXELS / (org_width * org_height)) ** 0.5
        new_width = int(org_width * scale_factor)
        new_height = int(org_height * scale_factor)
        pil_image.thumbnail((new_width, new_height))


def base64_from_image(img_path: str) -> str:
    """Convert image to base64 string.
    
    Args:
        img_path: Path to the image file
        
    Returns:
        Base64 encoded image string with data URI prefix
    """
    pil_image = PIL.Image.open(img_path)
    img_format = pil_image.format if pil_image.format else "PNG"
    
    resize_image(pil_image)
    
    with io.BytesIO() as img_buffer:
        pil_image.save(img_buffer, format=img_format)
        img_buffer.seek(0)
        img_b64 = (
            f"data:image/{img_format.lower()};base64," 
            + base64.b64encode(img_buffer.read()).decode('utf-8')
        )
    
    return img_b64


def get_images_from_folder(folder: str = None) -> List[Path]:
    """Get all image files from a folder.
    
    Args:
        folder: Folder path to search for images
        
    Returns:
        List of image file paths
    """
    if folder is None:
        folder = config.IMG_FOLDER
    
    folder_path = Path(folder)
    if not folder_path.exists():
        return []
    
    # Common image extensions
    image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'}
    
    image_files = [
        f for f in folder_path.iterdir() 
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    return sorted(image_files)
