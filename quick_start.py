#!/usr/bin/env python3
"""Quick start script for the adaptive control implementation."""

import subprocess
import sys
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        if e.stdout:
            print(f"Output: {e.stdout}")
        if e.stderr:
            print(f"Error: {e.stderr}")
        return False


def main():
    """Main quick start function."""
    print("Adaptive Control Implementation - Quick Start")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("Error: Python 3.10+ is required")
        sys.exit(1)
    
    print(f"Python version: {sys.version}")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("Failed to install dependencies. Please check your Python environment.")
        sys.exit(1)
    
    # Run basic test
    if not run_command("python test_system.py", "Running system tests"):
        print("System tests failed. Please check the installation.")
        sys.exit(1)
    
    # Run modernized example
    if not run_command("python modernized_example.py", "Running modernized example"):
        print("Modernized example failed. Please check the installation.")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("QUICK START COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Run the interactive demo: streamlit run demo_app.py")
    print("2. Try different controllers: python adaptive_control_demo.py --controller mrac")
    print("3. Run benchmarks: python adaptive_control_demo.py --benchmark")
    print("4. Read the README.md for more information")
    print("\nSafety reminder: This is for research/education only!")
    print("Do not use on real hardware without expert review.")
    print("=" * 50)


if __name__ == "__main__":
    main()
