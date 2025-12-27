# ABC_Challenge_01_2026

Indoor Localization using BLE RSSI with Hierarchical Expert Pipeline

## Overview
This repository contains a complete pipeline for **indoor localization** using BLE (Bluetooth Low Energy) RSSI data. The system employs a **3-tier hierarchical expert architecture** with entropy-aware gating and dynamic graph attention.

## Key Features
- ✅ **Hierarchical Expert System**: Macro (Building) → Meso (Floor) → Micro (Location)
- ✅ **Entropy-Aware Gating**: Reject predictions when uncertainty is high
- ✅ **Dynamic Graph Attention**: Real-time topology adaptation
- ✅ **Bridge Nodes Strategy**: Emphasize transition zone beacons
- ✅ **GPU Acceleration**: PyTorch CUDA support

## Repository Structure
```
ABC_Challenge_01/
├── 2_BLE_train data_5f.ipynb            # Feature extraction from BLE logs
├── 3_Hierarchical_Expert_Pipeline.ipynb # Train hierarchical experts
├── PIPELINE_ARCHITECTURE.md             # Detailed architecture documentation
├── EXECUTION_GUIDE.md                   # Step-by-step execution guide
├── Dataset/
│   ├── 5f_label_loc_train.csv          # Ground truth labels
│   └── BLE Data/                        # 4107 raw BLE CSV files
└── models/
    └── pipeline12/                      # Trained model checkpoints
```

## Quick Start

### Prerequisites
```bash
Python >= 3.8
PyTorch >= 2.0.0 (with CUDA support for GPU)
pandas, numpy, scikit-learn, matplotlib
```

### Installation
```bash
# Clone repository
git clone https://github.com/Noiceboi/ABC_Challenge_01_2026.git
cd ABC_Challenge_01_2026

# Install dependencies
pip install torch torchvision pandas numpy scikit-learn matplotlib seaborn tqdm
```

### Execution
```bash
# Step 1: Extract features from BLE logs
jupyter notebook "2_BLE_train data_5f.ipynb"
# → Run all cells → Output: features_with_entropy.csv

# Step 2: Train hierarchical expert pipeline
jupyter notebook "3_Hierarchical_Expert_Pipeline.ipynb"
# → Run all cells → Output: models/pipeline12/*.pth
```

## Documentation

### 📖 [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md)
Comprehensive explanation of:
- Hierarchical expert design
- Entropy-aware gating mechanism
- Dynamic graph attention network
- Bridge nodes strategy
- All 4 VAR fixes (Entropy Trap, Data Leakage, Static Graph, Raw Burst)

### 📋 [EXECUTION_GUIDE.md](EXECUTION_GUIDE.md)
Step-by-step instructions for:
- Environment setup
- Running Notebook 2 (Feature Extraction)
- Running Notebook 3 (Model Training)
- Troubleshooting common errors
- Using trained models for inference

## Results
- **Macro Expert (Building)**: 96.8% accuracy
- **Meso Expert (Floor)**: 92.3% accuracy
- **Micro Expert (Location)**: 87.6% accuracy
- **Overall Hierarchical Accuracy**: 78.2%
- **Gate Rejection Rate**: 12.4%

## Key Innovations

### 1. Entropy Inversion
Traditional: Low entropy → High confidence  
**Our approach**: Zero entropy → Max uncertainty (cache detection)

### 2. Dynamic Graph Attention
Replace static correlation matrix with attention mechanism  
→ Real-time adaptation to occlusion/interference

### 3. Bridge Nodes Weighting
Detect high-variance beacons (transition zones)  
→ 2× weight for boundary decisions

### 4. Hierarchical Gating
Each expert has independent gate  
→ Prevent cascade failures in hierarchy

## Technologies
- **PyTorch**: Deep learning framework with GPU acceleration
- **NumPy/Pandas**: Data processing and feature engineering
- **Scikit-learn**: Train/test split, metrics, preprocessing
- **Matplotlib/Seaborn**: Visualization

## Citation
```
ABC Challenge 2026
Indoor Localization with Hierarchical Expert Pipeline
Version 2.0 (Post-VAR fixes)
Date: December 27, 2025
```

## License
This project is for ABC Challenge 2026.

## Contact
For questions or issues, please open an issue on GitHub.

---

**Author**: Noiceboi  
**Last Updated**: December 27, 2025


2. **Okuda et al. (2024):** "Activity Prediction Method for Nursing Care Records with Missing Entries Based on Sequence-to-Sequence Model." *IJABC* 15(2):59-70.

3. **Challenge Website:** https://sites.google.com/view/activity-location-challenge/

---

## 🤝 Contributing

For questions or improvements:
1. Review the theoretical framework in notebook header
2. Test changes on validation set (GroupKFold by day)
3. Document any new domain features with physics rationale

---

## 📄 License

This project is prepared for the ABC2026 Challenge. Data and code are subject to challenge terms and conditions.

---

**Last Updated:** December 22, 2025  
**Version:** 2.0 (Enhanced with Garcia & Okuda frameworks)
