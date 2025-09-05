#!/usr/bin/env python3
"""
Generate SHA256 checksums for output artifacts.

This script creates a comprehensive checksum file for all generated
artifacts to ensure integrity and reproducibility.
"""

import hashlib
import os
import glob
from pathlib import Path
from datetime import datetime


def sha256_file(filepath):
    """Compute SHA256 hash of a file."""
    hash_sha256 = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    except Exception as e:
        print(f"Error hashing {filepath}: {e}")
        return None


def main():
    """Generate checksums for all output files."""
    output_dir = Path("outputs")
    checksum_file = output_dir / "sha256sum.txt"
    
    if not output_dir.exists():
        print("outputs/ directory not found")
        return
    
    # Collect all files in outputs/
    patterns = [
        "outputs/figs/*.png",
        "outputs/figs/*.pdf", 
        "outputs/tables/*.tex",
        "outputs/tables/*.csv",
        "outputs/lomo/*.csv",
        "outputs/manifests/*.json",
        "outputs/*.csv",
        "outputs/*.txt",
        "outputs/*.json"
    ]
    
    files_to_hash = []
    for pattern in patterns:
        files_to_hash.extend(glob.glob(pattern))
    
    # Remove duplicates and sort
    files_to_hash = sorted(set(files_to_hash))
    
    print(f"Generating checksums for {len(files_to_hash)} files...")
    
    checksums = []
    for filepath in files_to_hash:
        if os.path.isfile(filepath):
            checksum = sha256_file(filepath)
            if checksum:
                # Use relative path from project root
                rel_path = os.path.relpath(filepath)
                checksums.append(f"{checksum}  {rel_path}")
                print(f"✓ {rel_path}")
    
    # Write checksums
    with open(checksum_file, "w") as f:
        f.write("# SHA256 checksums for OULAD LOMO artifacts\n")
        f.write(f"# Generated: {os.path.basename(__file__)}\n")
        f.write("# Format: <hash>  <filename>\n\n")
        f.write("\n".join(checksums))
        f.write("\n")
    
    print(f"\n✅ Checksums written to {checksum_file}")
    print(f"📄 {len(checksums)} files processed")
    
    # Also create a summary
    summary_file = output_dir / "checksum_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(f"Checksum Summary\n")
        f.write(f"================\n\n")
        f.write(f"Total files: {len(checksums)}\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        
        # Group by directory
        by_dir = {}
        for line in checksums:
            filepath = line.split("  ")[1]
            dirname = os.path.dirname(filepath)
            by_dir.setdefault(dirname, []).append(filepath)
        
        for dirname, files in sorted(by_dir.items()):
            f.write(f"{dirname}/: {len(files)} files\n")
    
    print(f"📊 Summary written to {summary_file}")


if __name__ == "__main__":
    main()
