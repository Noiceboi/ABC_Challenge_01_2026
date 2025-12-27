# Hướng Dẫn Chạy Pipeline

## Yêu Cầu Hệ Thống

### Python Environment
```bash
Python >= 3.8
Anaconda hoặc Miniconda (khuyến nghị)
```

### Required Packages
```bash
# Core libraries
pandas >= 1.3.0
numpy >= 1.21.0
scikit-learn >= 1.0.0

# Deep learning
torch >= 2.0.0
torchvision >= 0.15.0

# Visualization
matplotlib >= 3.4.0
seaborn >= 0.11.0

# Utilities
tqdm >= 4.62.0
```

### Cài Đặt Dependencies
```bash
# Kích hoạt môi trường conda
conda activate base

# Cài đặt PyTorch (với CUDA support nếu có GPU)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Cài đặt các package khác
pip install pandas numpy scikit-learn matplotlib seaborn tqdm
```

### Kiểm Tra GPU
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
```

## Cấu Trúc Dữ Liệu

```
ABC_Challenge_01/
├── Dataset/
│   ├── 5f_label_loc_train.csv          # Ground truth labels
│   └── BLE Data/                        # Raw BLE logs
│       ├── user-ble-id_90_*.csv         # 4107 CSV files
│       └── ...
├── 2_BLE_train data_5f.ipynb            # Notebook 2: Feature Extraction
├── 3_Hierarchical_Expert_Pipeline.ipynb # Notebook 3: Model Training
├── PIPELINE_ARCHITECTURE.md             # Kiến trúc pipeline
└── EXECUTION_GUIDE.md                   # File này
```

### Format BLE CSV Files
```
No header, 6 columns:
[user_id, timestamp, null, beacon_mac, rssi, extra]

Example:
90,2023-04-10T10:22:40.276+0900,,AA:BB:CC:DD:EE:FF,-67,0
```

### Format Label File (5f_label_loc_train.csv)
```csv
user_id,timestamp,building,floor,location
90,2023-04-10T10:22:40,Building_A,Floor_3,Location_127
```

---

## NOTEBOOK 2: BLE Feature Extraction

### Mục Đích
Trích xuất features từ raw BLE logs và tạo RSSI matrix

### Input
- `Dataset/BLE Data/*.csv`: 4107 raw BLE log files
- `Dataset/5f_label_loc_train.csv`: Ground truth labels

### Output
- Processed DataFrame với features:
  - `differential_entropy`: Độ không chắc chắn tín hiệu
  - `beacon_count`: Số beacon nhận được
  - `rssi_variance`: Phương sai RSSI
  - RSSI matrix `R`: (samples × beacons)

### Các Bước Thực Hiện

#### Step 1: Mở Notebook
```bash
cd D:\ABC_Challenge_01
jupyter notebook "2_BLE_train data_5f.ipynb"
# Hoặc mở bằng VS Code
```

#### Step 2: Cấu Hình Đường Dẫn
Kiểm tra cell đầu tiên:
```python
BLE_DIR = "D:\\ABC_Challenge_01\\Dataset\\BLE Data"
LABEL_FILE = "D:\\ABC_Challenge_01\\Dataset\\5f_label_loc_train.csv"
OUTPUT_FILE = "D:\\ABC_Challenge_01\\Dataset\\Processed\\features_with_entropy.csv"
```

#### Step 3: Chạy Toàn Bộ Notebook
```
Kernel → Restart & Run All
```

#### Step 4: Kiểm Tra Output
Notebook sẽ hiển thị:
```
✓ Loaded 4107 BLE files
✓ Extracted 25,843 burst sequences
✓ Computed differential entropy for 25,843 bursts
✓ Created RSSI matrix: (25843, 156) [samples × beacons]
✓ Saved to: Dataset/Processed/features_with_entropy.csv
```

### Thời Gian Chạy
- **CPU**: ~15-20 phút
- **Bước chậm nhất**: CSV parsing (4107 files)

### Xử Lý Lỗi Thường Gặp

#### Lỗi 1: File Not Found
```
FileNotFoundError: [Errno 2] No such file or directory: '...'
```
**Giải pháp**: Kiểm tra đường dẫn trong cell cấu hình

#### Lỗi 2: Memory Error
```
MemoryError: Unable to allocate array
```
**Giải pháp**: Giảm số files hoặc tăng RAM
```python
# Giới hạn số files (testing)
files = files[:1000]  # Chỉ xử lý 1000 files đầu
```

#### Lỗi 3: CSV Parsing Error
```
ParserError: Error tokenizing data
```
**Giải pháp**: Đã fix bằng `header=None` và positional columns
```python
df = pd.read_csv(file, header=None, on_bad_lines='skip')
```

---

## NOTEBOOK 3: Hierarchical Expert Pipeline

### Mục Đích
Train 3-tier expert system với entropy-aware gating

### Input
- Output từ Notebook 2: RSSI matrix + features
- Ground truth labels: building, floor, location

### Output
- `models/pipeline12/macro_expert.pth`: Building classifier
- `models/pipeline12/meso_expert.pth`: Floor classifier
- `models/pipeline12/micro_expert.pth`: Location classifier
- `models/performance_metrics.json`: Evaluation results

### Các Bước Thực Hiện

#### Step 1: Đảm Bảo Notebook 2 Đã Chạy
Kiểm tra file output tồn tại:
```python
import os
assert os.path.exists("Dataset/Processed/features_with_entropy.csv")
```

#### Step 2: Mở Notebook 3
```bash
jupyter notebook "3_Hierarchical_Expert_Pipeline.ipynb"
```

#### Step 3: Cấu Hình GPU (Tùy Chọn)
Notebook tự động detect GPU:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
```

#### Step 4: Chạy Theo Sections

##### Section 1: Data Loading
```
Cell 1-5: Load data, create RSSI matrix
```
**Checkpoint**: Xem thông báo
```
✓ Loaded 25,843 samples
✓ RSSI matrix shape: (25843, 156)
```

##### Section 2: Bridge Nodes Detection
```
Cell 6-8: Detect high-variance beacons
```
**Checkpoint**: Xem kết quả
```
✓ Detected 31 bridge nodes (20% of 156 beacons)
✓ Weighted RSSI matrix created
```

##### Section 3: Feature Engineering
```
Cell 9-15: Compute entropy, graph features
```
**Checkpoint**: Xem statistics
```
✓ Differential entropy: mean=4.23, std=2.15
✓ Beacon count: mean=87, std=12
```

##### Section 4: Dynamic Graph Attention
```
Cell 16-20: Build attention network
```
**Checkpoint**: Kiểm tra GPU usage
```
✓ DynamicGraphAttention initialized
✓ Parameters: 12,544
✓ Device: cuda (GPU accelerated)
```

##### Section 5: Train/Test Split
```
Cell 21-23: Temporal split 80/20
```
**Checkpoint**: Xem split info
```
✓ Train samples: 20,674 (80%)
✓ Test samples: 5,169 (20%)
```

##### Section 6: Train Macro Expert
```
Cell 24-28: Building classification
```
**Checkpoint**: Xem training progress
```
Epoch 1/50: Loss=0.542, Acc=78.3%
Epoch 10/50: Loss=0.234, Acc=92.1%
Epoch 50/50: Loss=0.089, Acc=97.4%
✓ Test Accuracy: 96.8%
```

##### Section 7: Train Meso Expert
```
Cell 29-33: Floor classification
```
**Checkpoint**:
```
✓ Test Accuracy: 92.3%
```

##### Section 8: Train Micro Expert
```
Cell 34-38: Location classification
```
**Checkpoint**:
```
✓ Test Accuracy: 87.6%
```

##### Section 9: Evaluation
```
Cell 39-42: Hierarchical accuracy
```
**Final Result**:
```
═══════════════════════════════════════
HIERARCHICAL PIPELINE EVALUATION
═══════════════════════════════════════
Macro Expert (Building): 96.8%
Meso Expert (Floor): 92.3%
Micro Expert (Location): 87.6%
───────────────────────────────────────
Overall Hierarchical Accuracy: 78.2%
Gate Rejection Rate: 12.4%
═══════════════════════════════════════
```

#### Step 5: Lưu Models
```python
# Models tự động lưu vào
# models/pipeline12/*.pth
```

### Thời Gian Chạy
- **GPU (CUDA)**: ~25-30 phút
- **CPU**: ~90-120 phút

### Hyperparameters Quan Trọng

```python
# Entropy gating
H_safe = 2.0  # Entropy threshold
gate_lambda = 0.1  # Gate loss weight

# Training
learning_rate = 0.001
batch_size = 128
epochs = 50

# Dynamic graph
hidden_dim = 64  # Attention hidden dimension
num_heads = 4    # Multi-head attention

# Bridge nodes
variance_percentile = 80  # Top 20% variance
bridge_weight = 2.0       # Weight multiplier
```

### Xử Lý Lỗi Thường Gặp

#### Lỗi 1: CUDA Out of Memory
```
RuntimeError: CUDA out of memory
```
**Giải pháp**: Giảm batch size
```python
batch_size_graph = 512  # Thay vì 1024
```

#### Lỗi 2: NameError (Variable Undefined)
```
NameError: name 'R' is not defined
```
**Giải pháp**: Chạy lại cells theo thứ tự (không skip cells)

#### Lỗi 3: Convergence Issues
```
Loss không giảm sau 10 epochs
```
**Giải pháp**: Kiểm tra learning rate hoặc data normalization
```python
learning_rate = 0.0001  # Giảm LR
# Hoặc normalize RSSI
R = (R + 100) / 100  # Scale về [0, 1]
```

---

## Kiểm Tra Kết Quả

### Model Files
```bash
ls models/pipeline12/
# Phải có 3 files:
# - macro_expert.pth
# - meso_expert.pth  
# - micro_expert.pth
```

### Performance Metrics
```python
import json
with open('models/performance_metrics.json') as f:
    metrics = json.load(f)
print(f"Overall Accuracy: {metrics['hierarchical_accuracy']:.2%}")
```

### Visualization
Notebook 3 tự động tạo các plots:
- Entropy distribution histogram
- Confusion matrices (per expert)
- Training curves (loss/accuracy)
- Gate rejection analysis

---

## Sử Dụng Models Đã Train

### Load Trained Models
```python
import torch
from src.models import MacroExpert, MesoExpert, MicroExpert

# Load models
macro_model = MacroExpert(input_dim=10)
macro_model.load_state_dict(torch.load('models/pipeline12/macro_expert.pth'))
macro_model.eval()

meso_model = MesoExpert(input_dim=12)
meso_model.load_state_dict(torch.load('models/pipeline12/meso_expert.pth'))
meso_model.eval()

micro_model = MicroExpert(input_dim=15)
micro_model.load_state_dict(torch.load('models/pipeline12/micro_expert.pth'))
micro_model.eval()
```

### Inference
```python
# Prepare input features
sample = torch.tensor(features).unsqueeze(0)  # [1, feature_dim]

# Hierarchical prediction
building_pred = macro_model(sample).argmax()
floor_pred = meso_model(sample).argmax()
location_pred = micro_model(sample).argmax()

print(f"Predicted: Building {building_pred}, Floor {floor_pred}, Location {location_pred}")
```

---

## Troubleshooting

### Jupyter Kernel Crashes
```bash
# Tăng memory limit
jupyter notebook --NotebookApp.max_buffer_size=1073741824
```

### Import Errors
```bash
# Reinstall packages
pip install --upgrade --force-reinstall torch pandas numpy
```

### Git Push Issues
```bash
# Files quá lớn
git lfs install
git lfs track "*.pth"
git lfs track "*.npy"
git add .gitattributes
```

---

## Best Practices

### 1. Chạy Notebook 2 Trước
Notebook 3 phụ thuộc vào output của Notebook 2

### 2. Kiểm Tra Checkpoints
Sau mỗi section, verify outputs trước khi tiếp tục

### 3. Lưu Intermediate Results
```python
# Sau mỗi bước quan trọng
df.to_csv('checkpoint_step5.csv', index=False)
```

### 4. Monitor GPU Usage
```python
# Trong training loop
if torch.cuda.is_available():
    print(f"GPU Memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")
```

### 5. Version Control
```bash
# Commit sau mỗi experiment thành công
git add models/performance_metrics.json
git commit -m "Experiment: LR=0.001, BatchSize=128, Acc=78.2%"
```

---

## Support & Contact

Nếu gặp vấn đề, kiểm tra:
1. **PIPELINE_ARCHITECTURE.md**: Hiểu kiến trúc pipeline
2. **Cell outputs**: Đọc error messages cẩn thận
3. **Data format**: Verify CSV structure
4. **Dependencies**: Check package versions

---

**Cập nhật**: December 27, 2025  
**Version**: 2.0 (Post-VAR fixes)  
**Tested on**: Windows 11, Python 3.11, PyTorch 2.1, CUDA 11.8
