#!/usr/bin/env python3
"""Example: Basic Usage of EEG Processing Tool"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from process_eeg import process_eeg_file

def main():
    print("="*60)
    print("EEG Processing Tool - Usage Example")
    print("="*60)
    
    # Example 1: Process an EDF file
    print("\n1. Trying to process EDF file...")
    edf_file = "data/sample.edf"
    
    if os.path.exists(edf_file):
        data_file, report_file = process_eeg_file(edf_file, output_dir="output")
        print(f"   Success! Features: {data_file}")
        print(f"   Report: {report_file}")
    else:
        print(f"   EDF file not found: {edf_file}")
        print("   Please place a sample EDF file in the data/ directory.")
    
    # Example 2: Process an OpenBCI file
    print("\n2. Trying to process OpenBCI file...")
    openbci_file = "data/openbci_sample.txt"
    
    if os.path.exists(openbci_file):
        data_file, report_file = process_eeg_file(openbci_file, output_dir="output")
        print(f"   Success! Features: {data_file}")
        print(f"   Report: {report_file}")
    else:
        print(f"   OpenBCI file not found: {openbci_file}")
        print("   Please place a sample OpenBCI file in the data/ directory.")
    
    print("\n" + "="*60)
    print("Example completed!")
    print("="*60)

if __name__ == "__main__":
    main()
