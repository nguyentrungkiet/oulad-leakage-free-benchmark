#!/usr/bin/env python3
"""
Validate OULAD LOMO artifacts structure and completeness.

This script checks that all expected files are present and have
valid structure for reproducibility and publication.
"""

import os
import json
import glob
from pathlib import Path
import pandas as pd


class ArtifactValidator:
    """Validator for OULAD LOMO artifacts."""
    
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.checks_passed = 0
        self.total_checks = 0
    
    def check(self, condition, message, warning=False):
        """Record a check result."""
        self.total_checks += 1
        if condition:
            self.checks_passed += 1
            print(f"✅ {message}")
        else:
            if warning:
                self.warnings.append(message)
                print(f"⚠️  {message}")
            else:
                self.errors.append(message)
                print(f"❌ {message}")
    
    def validate_directory_structure(self):
        """Check that required directories exist."""
        print("🔍 Validating directory structure...")
        
        required_dirs = [
            "outputs",
            "outputs/figs", 
            "outputs/tables",
            "outputs/lomo",
            "tests",
            "scripts"
        ]
        
        for dirname in required_dirs:
            self.check(
                os.path.exists(dirname),
                f"Directory {dirname}/ exists"
            )
    
    def validate_core_files(self):
        """Check that core files exist."""
        print("\n📄 Validating core files...")
        
        required_files = [
            "README.md",
            "LICENSE", 
            "CITATION.cff",
            "conda.yml",
            "run_e2e.sh",
            "benchmark_oulad.py",
            "plots.py",
            "tables.py",
            "splits.json",
            "tests/test_anti_leakage.py",
            "scripts/make_checksums.py",
            "scripts/validate_artifacts.py"
        ]
        
        for filename in required_files:
            self.check(
                os.path.exists(filename),
                f"Core file {filename} exists"
            )
    
    def validate_output_artifacts(self):
        """Check that output artifacts are present."""
        print("\n📊 Validating output artifacts...")
        
        # Check for key figures
        fig_patterns = [
            "outputs/figs/*ci*.png",
            "outputs/figs/reliability*.png",
            "outputs/figs/decision_curve*.png"
        ]
        
        for pattern in fig_patterns:
            files = glob.glob(pattern)
            self.check(
                len(files) > 0,
                f"Found figures matching {pattern} ({len(files)} files)",
                warning=True
            )
        
        # Check for tables
        table_files = glob.glob("outputs/tables/*.tex")
        self.check(
            len(table_files) > 0,
            f"Found LaTeX tables ({len(table_files)} files)",
            warning=True
        )
        
        # Check for LOMO predictions
        lomo_files = glob.glob("outputs/lomo/preds_*.csv")
        self.check(
            len(lomo_files) > 0,
            f"Found LOMO predictions ({len(lomo_files)} files)",
            warning=True
        )
    
    def validate_data_integrity(self):
        """Check data file integrity."""
        print("\n🔍 Validating data integrity...")
        
        # Check splits.json format
        try:
            with open("splits.json", "r") as f:
                splits = json.load(f)
            
            # Check for LOMO format
            if "folds" in splits:
                self.check(
                    splits.get("format") == "lomo_cv",
                    "splits.json has LOMO CV format"
                )
                
                self.check(
                    len(splits.get("folds", [])) > 0,
                    f"LOMO folds present ({len(splits.get('folds', []))} folds)"
                )
            else:
                # Legacy format
                self.check(
                    "train" in splits and "test" in splits,
                    "splits.json has train/test keys"
                )
                
                self.check(
                    len(splits.get("train", [])) > 0,
                    f"Train splits non-empty ({len(splits.get('train', []))} entries)"
                )
            
        except Exception as e:
            self.check(False, f"splits.json is valid JSON: {e}")
        
        # Check CITATION.cff format  
        try:
            with open("CITATION.cff", "r") as f:
                citation = f.read()
            
            self.check(
                "cff-version:" in citation,
                "CITATION.cff has cff-version"
            )
            
            self.check(
                "title:" in citation,
                "CITATION.cff has title"
            )
            
        except Exception as e:
            self.check(False, f"CITATION.cff is readable: {e}")
    
    def validate_checksums(self):
        """Check if checksums are available."""
        print("\n🔐 Validating checksums...")
        
        checksum_file = "outputs/sha256sum.txt"
        self.check(
            os.path.exists(checksum_file),
            f"Checksum file {checksum_file} exists",
            warning=True
        )
        
        if os.path.exists(checksum_file):
            with open(checksum_file, "r") as f:
                lines = [line for line in f if not line.startswith("#") and line.strip()]
            
            self.check(
                len(lines) > 0,
                f"Checksums file contains {len(lines)} entries"
            )
    
    def generate_report(self):
        """Generate final validation report."""
        print("\n" + "="*60)
        print("VALIDATION REPORT")
        print("="*60)
        
        print(f"✅ Checks passed: {self.checks_passed}/{self.total_checks}")
        
        if self.warnings:
            print(f"\n⚠️  Warnings ({len(self.warnings)}):")
            for warning in self.warnings:
                print(f"   • {warning}")
        
        if self.errors:
            print(f"\n❌ Errors ({len(self.errors)}):")
            for error in self.errors:
                print(f"   • {error}")
        
        # Overall status
        if self.errors:
            print(f"\n🚨 VALIDATION FAILED: {len(self.errors)} errors found")
            return False
        elif self.warnings:
            print(f"\n⚠️  VALIDATION PASSED WITH WARNINGS: {len(self.warnings)} warnings")
            return True
        else:
            print(f"\n🎉 VALIDATION PASSED: All checks successful!")
            return True


def main():
    """Run artifact validation."""
    print("🔍 OULAD LOMO Artifact Validation")
    print("=" * 50)
    
    validator = ArtifactValidator()
    
    # Run all validation checks
    validator.validate_directory_structure()
    validator.validate_core_files()
    validator.validate_output_artifacts()
    validator.validate_data_integrity()
    validator.validate_checksums()
    
    # Generate report
    success = validator.generate_report()
    
    # Exit with appropriate code
    exit(0 if success else 1)


if __name__ == "__main__":
    main()
