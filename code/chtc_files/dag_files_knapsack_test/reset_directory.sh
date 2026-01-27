#!/bin/bash

# Script to reset directory to baseline state
# Keeps: code/, data/, and all .sub, .sh, .dag files
# Empties: logs/, outputs/
# Deletes: everything else

set -e  # Exit on error

# Define directories to keep
KEEP_DIRS=(
    ".ci"
    "code"
    "data"
    "logs"
    "outputs"
)

# Function to check if a file should be kept based on extension
should_keep_file() {
    local file="$1"
    
    # Keep if it's a directory in the keep list
    if [ -d "$file" ]; then
        for dir in "${KEEP_DIRS[@]}"; do
            if [ "$file" = "$dir" ]; then
                return 0
            fi
        done
        return 1
    fi
    
    # Keep files with .sub, .sh, or .dag extensions
    if [[ "$file" == *.sub ]] || [[ "$file" == *.sh ]] || [[ "$file" == *.dag ]]; then
        return 0
    fi
    
    return 1
}

echo "=========================================="
echo "Directory Reset Script"
echo "=========================================="
echo ""
echo "This script will:"
echo "  - Keep 'code/' and 'data/' directories intact"
echo "  - Keep all .sub, .sh, and .dag files"
echo "  - Empty 'logs/' and 'outputs/' directories"
echo "  - Delete all other files and directories"
echo ""

# Show what will be deleted
echo "Files/directories that will be DELETED:"
for item in *; do
    if ! should_keep_file "$item"; then
        echo "  - $item"
    fi
done

echo ""
read -p "Do you want to continue? (yes/no): " confirm

if [[ "$confirm" != "yes" ]]; then
    echo "Operation cancelled."
    exit 0
fi

echo ""
echo "Starting cleanup..."

# Empty logs directory
if [ -d "logs" ]; then
    echo "Emptying logs/ directory..."
    rm -rf logs/*
    rm -rf logs/.*  2>/dev/null || true
fi

# Empty outputs directory
if [ -d "outputs" ]; then
    echo "Emptying outputs/ directory..."
    rm -rf outputs/*
    rm -rf outputs/.*  2>/dev/null || true
fi

# Delete everything else
for item in *; do
    # Skip if should keep
    if should_keep_file "$item"; then
        continue
    fi
    
    echo "Deleting: $item"
    rm -rf "$item"
done

# Also check for hidden files (except . and ..)
for item in .[^.]*; do
    if [ -e "$item" ]; then
        # Skip if should keep
        if should_keep_file "$item"; then
            continue
        fi
        
        echo "Deleting hidden item: $item"
        rm -rf "$item"
    fi
done

mkdir outputs/raw/
mkdir outputs/starts/

echo ""
echo "=========================================="
echo "Cleanup complete!"
echo "=========================================="
echo ""
echo "Preserved:"
echo "  - code/ (with all contents)"
echo "  - data/ (with all contents)"
echo "  - All .sub files"
echo "  - All .sh files"
echo "  - All .dag files"
echo "  - .ci directory"
echo ""
echo "Emptied:"
echo "  - logs/"
echo "  - outputs/"