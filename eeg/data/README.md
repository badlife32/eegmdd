# Data Directory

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
