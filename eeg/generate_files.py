import os

def create_readme():
    content = """# EEG Signal Processing Tool

A comprehensive Python tool for processing and analyzing EEG (Electroencephalography) data.

![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Features

- **Multi-format Support**: EDF (European Data Format) and OpenBCI RAW formats
- **Signal Preprocessing**: Band-pass filtering (0.5-70 Hz), notch filtering (50 Hz), ICA artifact removal
- **Feature Extraction**: Welch power spectrum, band power (Theta, Alpha, Beta, Gamma)
- **Depression Risk Assessment**: Theta/Alpha ratio, hemisphere asymmetry analysis
- **Visualization**: Waveform plots, power spectrum, correlation matrix, ERP analysis
- **Report Generation**: Automated Markdown report with embedded charts

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/eeg-processing.git
cd eeg-processing

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Command Line Interface

```bash
# Basic usage
python process_eeg.py input_data.edf

# With custom output directory
python process_eeg.py input_data.edf output_results

# Process OpenBCI data
python process_eeg.py openbci_recording.txt
```

### Python API

```python
from process_eeg import process_eeg_file

# Process an EEG file
data_file, report_file = process_eeg_file(
    input_path="data/sample.edf",
    output_dir="output"
)

print(f"Features saved to: {data_file}")
print(f"Report saved to: {report_file}")
```

## Project Structure

```
eeg-processing/
├── process_eeg.py        # Main processing script
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore configuration
├── README.md            # Project documentation
├── data/                # Sample data directory
│   └── README.md        # Data directory description
├── examples/            # Usage examples
│   └── basic_usage.py   # Example script
└── output/              # Generated output (auto-created)
```

## Requirements

- numpy >= 1.24.0
- mne >= 1.5.0
- scipy >= 1.10.0
- matplotlib >= 3.7.0

## Example Output

After processing an EEG file, the following files are generated:

- `{filename}_features.csv` - Extracted EEG features (band powers, asymmetry indices)
- `{filename}_raw_data.csv` - Raw EEG data in CSV format
- `{filename}_report.md` - Comprehensive analysis report with charts

## EEG Features Extracted

### Frequency Bands

| Band | Frequency Range | Description |
|------|-----------------|-------------|
| Delta | 1-4 Hz | Deep sleep |
| Theta | 4-8 Hz | Drowsiness, meditation |
| Alpha | 8-13 Hz | Relaxed wakefulness |
| Beta | 13-30 Hz | Active thinking, concentration |
| Gamma | 31-45 Hz | High-level cognition |

### Depression Indicators

- **Theta/Alpha Ratio**: Elevated in depression
- **Hemisphere Asymmetry**: Abnormal left-right brain activity  
- **Alpha Power**: Reduced in depressed patients

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License.

## Acknowledgments

- [MNE-Python](https://mne.tools/) for EEG processing
- [SciPy](https://scipy.org/) for signal processing
- [NumPy](https://numpy.org/) for numerical computations
- [Matplotlib](https://matplotlib.org/) for visualization
"""
    with open('README.md', 'w', encoding='utf-8') as f:
        f.write(content)
    print("README.md updated")

def create_example():
    content = '''#!/usr/bin/env python3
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
    print("\\n1. Trying to process EDF file...")
    edf_file = "data/sample.edf"
    
    if os.path.exists(edf_file):
        data_file, report_file = process_eeg_file(edf_file, output_dir="output")
        print(f"   Success! Features: {data_file}")
        print(f"   Report: {report_file}")
    else:
        print(f"   EDF file not found: {edf_file}")
        print("   Please place a sample EDF file in the data/ directory.")
    
    # Example 2: Process an OpenBCI file
    print("\\n2. Trying to process OpenBCI file...")
    openbci_file = "data/openbci_sample.txt"
    
    if os.path.exists(openbci_file):
        data_file, report_file = process_eeg_file(openbci_file, output_dir="output")
        print(f"   Success! Features: {data_file}")
        print(f"   Report: {report_file}")
    else:
        print(f"   OpenBCI file not found: {openbci_file}")
        print("   Please place a sample OpenBCI file in the data/ directory.")
    
    print("\\n" + "="*60)
    print("Example completed!")
    print("="*60)

if __name__ == "__main__":
    main()
'''
    os.makedirs('examples', exist_ok=True)
    with open('examples/basic_usage.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("examples/basic_usage.py created")

def create_data_readme():
    content = """# Data Directory

This directory is intended for storing EEG data files.

## Supported Formats

- **EDF**: European Data Format (.edf)
- **OpenBCI RAW**: OpenBCI text format (.txt)

## File Naming Convention

For automatic patient information extraction, use one of the following formats:

```
# OpenBCI format
OpenBCI-RAW-姓名-性别-年龄-日期.txt

# Generic format
姓名_性别_年龄.edf
patient_姓名_性别_年龄.txt
```

## Example Files

Place your EEG data files here and run the processing tool:

```bash
python process_eeg.py data/sample.edf
python process_eeg.py data/openbci_recording.txt
```

## Notes

- Large data files (>100MB) may take time to process
- Ensure proper file permissions for reading
- Data files are excluded from git (see .gitignore)
"""
    os.makedirs('data', exist_ok=True)
    with open('data/README.md', 'w', encoding='utf-8') as f:
        f.write(content)
    print("data/README.md created")

if __name__ == "__main__":
    create_readme()
    create_example()
    create_data_readme()
    print("\\nAll files generated successfully!")
