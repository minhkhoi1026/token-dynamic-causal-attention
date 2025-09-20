#!/bin/bash

# Check if folder path is provided
if [ $# -lt 1 ]; then
    echo "Usage: $0 <folder_path>"
    echo "Example: $0 /path/to/folder"
    exit 1
fi

FOLDER_PATH="$1"

# Check if the folder exists
if [ ! -d "$FOLDER_PATH" ]; then
    echo "Error: Directory '$FOLDER_PATH' does not exist"
    exit 1
fi

# Find all .pt files and run the command on each
echo "Processing .pt files in '$FOLDER_PATH'..."
COUNT=0

# Use find to locate all .pt files
find "$FOLDER_PATH" -type f -name "*.pt" | while read -r FILE; do
    echo "Processing: $FILE"
    
    # Replace this line with your specific command
    echo "Running command on: $FILE"
    python draw_adj_heatmap.py --path $FILE
    # For example: python process.py "$FILE"
    
    # Increment the counter
    COUNT=$((COUNT+1))
done

echo "Completed processing $COUNT .pt files"
