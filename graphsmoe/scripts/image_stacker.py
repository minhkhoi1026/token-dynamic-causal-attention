#!/usr/bin/env python3
"""
Image Stacker - Creates a GIF from a folder of images
Usage: python image_stacker.py <folder_path> <output_gif> [duration] [loop]
Example: python image_stacker.py ./images/ output.gif 200 0
"""

import os
import sys
from PIL import Image
import glob
from natsort import natsorted  # For natural sorting of filenames

def create_gif(image_folder, output_path, duration=100, loop=0):
    """
    Create a GIF from all images in the specified folder.
    
    Parameters:
    - image_folder: Path to folder containing images
    - output_path: Path where the output GIF will be saved
    - duration: Duration of each frame in milliseconds (default: 100ms)
    - loop: Number of times to loop the GIF (0 = infinite, default)
    
    Supported image formats: JPG, JPEG, PNG, BMP, TIFF
    """
    # Check if folder exists
    if not os.path.isdir(image_folder):
        print(f"Error: Directory '{image_folder}' does not exist")
        return False
    
    # Get list of image files (supports common image formats)
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.gif']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_folder, ext)))
        image_files.extend(glob.glob(os.path.join(image_folder, ext.upper())))
    
    # Natural sort the files to maintain proper sequence (e.g., 1, 2, 10 instead of 1, 10, 2)
    image_files = natsorted(image_files)
    
    if not image_files:
        print(f"Error: No image files found in '{image_folder}'")
        return False
    
    print(f"Found {len(image_files)} images")
    
    # Load all images
    images = []
    for file in image_files:
        try:
            img = Image.open(file)
            images.append(img.copy())  # Create a copy to avoid closing issues
            print(f"Added: {file}")
        except Exception as e:
            print(f"Error loading {file}: {str(e)}")
    
    if not images:
        print("Error: Could not load any valid images")
        return False
    
    # Save as GIF
    try:
        print(f"Creating GIF at {output_path} (duration: {duration}ms, loop: {'infinite' if loop == 0 else loop})")
        images[0].save(
            output_path,
            format='GIF',
            append_images=images[1:],
            save_all=True,
            duration=duration,
            loop=loop,
            optimize=False
        )
        print(f"GIF created successfully: {output_path}")
        return True
    except Exception as e:
        print(f"Error creating GIF: {str(e)}")
        return False

if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <folder_path> <output_gif> [duration_ms] [loop]")
        print(f"Example: {sys.argv[0]} ./images/ output.gif 200 0")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    output_gif = sys.argv[2]
    
    # Optional arguments
    duration = 100  # Default: 100ms per frame
    loop = 0  # Default: infinite loop
    
    if len(sys.argv) > 3:
        try:
            duration = int(sys.argv[3])
        except ValueError:
            print("Error: Duration must be an integer (milliseconds)")
            sys.exit(1)
    
    if len(sys.argv) > 4:
        try:
            loop = int(sys.argv[4])
        except ValueError:
            print("Error: Loop must be an integer (0 = infinite)")
            sys.exit(1)
    
    # Create the GIF
    if not create_gif(folder_path, output_gif, duration, loop):
        sys.exit(1)
