# EEG Signal Processing Tool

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

## Acknowledgments

- [MNE-Python](https://mne.tools/) for EEG processing
- [SciPy](https://scipy.org/) for signal processing
- [NumPy](https://numpy.org/) for numerical computations
- [Matplotlib](https://matplotlib.org/) for visualization
