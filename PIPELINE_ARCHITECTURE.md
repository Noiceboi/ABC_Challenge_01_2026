# Hierarchical Expert Pipeline Architecture

## Tổng quan
Pipeline này được thiết kế để giải quyết bài toán **Indoor Localization** sử dụng dữ liệu BLE (Bluetooth Low Energy) RSSI với kiến trúc phân cấp 3 tầng experts.

## Kiến trúc Pipeline

### 1. Hierarchy of Experts (Phân cấp Chuyên gia)
```
┌─────────────────────────────────────────────────┐
│           MACRO EXPERT (Tầng 1)                 │
│   - Dự đoán: Building (Tòa nhà)                 │
│   - Input: Global features (entropy, variance)  │
│   - Output: Building ID                         │
└──────────────┬──────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────┐
│           MESO EXPERT (Tầng 2)                  │
│   - Dự đoán: Floor (Tầng)                       │
│   - Input: Building context + local features    │
│   - Output: Floor ID                            │
└──────────────┬──────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────┐
│           MICRO EXPERT (Tầng 3)                 │
│   - Dự đoán: Location (Vị trí cụ thể)          │
│   - Input: Building + Floor + fine features     │
│   - Output: Location ID                         │
└─────────────────────────────────────────────────┘
```

### 2. Entropy-Aware Gating Mechanism (Cơ chế Cổng Điều khiển)
**Vai trò**: Quyết định khi nào tin tưởng dự đoán của expert, khi nào từ chối

#### Cơ chế hoạt động:
- **Differential Entropy (H)**: Đo độ không chắc chắn của RSSI burst
- **Gate Logic**: 
  - `H < H_safe = 2.0` → Mở cổng → Tin tưởng dự đoán
  - `H > H_safe` → Đóng cổng → Từ chối dự đoán
  - `H > 9.0` → Cache detection (tín hiệu bị lưu đệm)

#### Gating Loss Function (Fixed):
```python
excess_entropy = max(0, H - H_safe)
cache_penalty = 100.0 if H > 9.0 else 0.0
gate_loss = (excess_entropy)² + cache_penalty
```

### 3. Dynamic Graph Attention Network
**Mục đích**: Thay thế correlation matrix tĩnh bằng topology động

#### Thành phần:
```python
class DynamicGraphAttention(nn.Module):
    - Query/Key/Value projections
    - Attention scores: A = softmax(Q @ K^T / √d)
    - Signal masking: Chặn beacon yếu (RSSI < -85 dBm)
    - Output: Refined RSSI features
```

#### Ưu điểm:
- ✅ Thích ứng real-time với occlusion/interference
- ✅ Học được quan hệ beacon-beacon từ dữ liệu
- ✅ Không bị data leakage (không dùng test set)

### 4. Bridge Nodes Strategy
**Khái niệm**: "Team Captain" beacons - những beacon ở vùng biên giới

#### Phát hiện Bridge Nodes:
```python
# 1. Tính variance của mỗi beacon
variance_per_beacon = np.var(R_train, axis=0)

# 2. Chọn top 20% variance cao nhất
threshold = np.percentile(variance_per_beacon, 80)
bridge_nodes = variance > threshold

# 3. Tăng trọng số 2× cho bridge nodes
weight_vector = np.where(bridge_nodes, 2.0, 1.0)
R_weighted = R * weight_vector
```

#### Lý do:
- Beacon có variance cao → nhận tín hiệu từ nhiều vị trí khác nhau
- Chứa thông tin về transition zones (tầng cầu thang, hành lang)
- Quan trọng cho boundary decisions (Building/Floor transitions)

### 5. Key Fixes (VAR Fact-Check)

#### Fix 1: Entropy Trap
**Vấn đề**: Zero variance → H=0 → Gate mở → Học từ tín hiệu cache  
**Giải pháp**:
```python
if std < 0.1 or len(unique_values) <= 2:
    return 10.0  # Max entropy (gate đóng)
```

#### Fix 2: Data Leakage
**Vấn đề**: Correlation matrix dùng cả test set → Biết trước topology  
**Giải pháp**:
```python
correlation_matrix = np.corrcoef(R_train.T)  # Chỉ dùng train set
```

#### Fix 3: Static Graph → Dynamic Attention
**Vấn đề**: Correlation tính 1 lần → Không thích ứng với occlusion  
**Giải pháp**: DynamicGraphAttention với attention scores per forward pass

#### Fix 4: Raw Burst Extraction
**Vấn đề**: Không trích xuất raw burst từ BLE logs  
**Giải pháp**:
```python
df = pd.read_csv(file, header=None)  # Headerless CSV
df.columns = ['user_id', 'timestamp', 'null', 'beacon_mac', 'rssi', 'extra']
# Tạo burst sequences theo timestamp
```

## Feature Engineering

### Global Features (Macro Expert)
- `differential_entropy`: Độ không chắc chắn tín hiệu
- `beacon_count`: Số lượng beacon nhận được
- `rssi_variance`: Phương sai RSSI
- `signal_range`: Khoảng giá trị RSSI (max - min)

### Local Features (Meso Expert)
- `building_entropy`: Entropy trong context building
- `floor_signature`: Fingerprint tầng từ beacon mạnh nhất
- `vertical_gradient`: Gradient tín hiệu theo chiều dọc

### Fine Features (Micro Expert)
- `dynamic_smoothness`: Độ mượt topology từ attention graph
- `graph_smoothness`: Độ mượt từ correlation matrix (baseline)
- `spatial_consistency`: Consistency với neighbor locations

## Training Strategy

### Temporal Split (80/20)
```python
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]
```
**Lý do**: BLE có temporal drift → Train/test phải theo thời gian

### Expert Training Order
1. **Macro Expert** → Building classification
2. **Meso Expert** → Floor classification (với ground truth building)
3. **Micro Expert** → Location classification (với ground truth building + floor)

### Loss Function
```python
total_loss = classification_loss + λ * gate_loss
# λ = 0.1: Balance giữa accuracy và gate quality
```

## GPU Optimization

### Vectorized Operations
```python
# Batch RSSI processing
batch = torch.tensor(R[i:i+1024]).to(device)
smoothness = compute_dynamic_smoothness_gpu(batch, dynamic_graph)
```

### Adaptive Batch Size
- GPU available: `batch_size = 1024`
- CPU only: `batch_size = 256`

### Device Management
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
```

## Performance Metrics

### Macro Expert (Building)
- Target Accuracy: **> 95%**
- Gate Rejection Rate: **< 10%**

### Meso Expert (Floor)
- Target Accuracy: **> 90%**
- Gate Rejection Rate: **< 15%**

### Micro Expert (Location)
- Target Accuracy: **> 85%**
- Gate Rejection Rate: **< 20%**

### Hierarchical Accuracy
```
Overall = P(Building) × P(Floor|Building) × P(Location|Floor,Building)
Target: > 75%
```

## Workflow Execution

### Notebook 2: BLE Feature Extraction
1. Load raw BLE CSV files (4107 files)
2. Extract burst sequences (20s windows)
3. Compute differential entropy per burst
4. Create RSSI matrix R (samples × beacons)
5. Save to `5f_label_loc_train.csv`

### Notebook 3: Hierarchical Expert Pipeline
1. Load processed data from Notebook 2
2. Detect bridge nodes (top 20% variance)
3. Build dynamic graph attention network
4. Split train/test (80/20 temporal)
5. Train Macro → Meso → Micro experts
6. Evaluate with entropy-aware gating
7. Save models to `models/` directory

## Key Innovations

### 1. Entropy Inversion
Traditional: Low entropy → High confidence  
**Our approach**: Zero entropy → Max uncertainty (cache detection)

### 2. Hierarchical Gating
Each expert có gate riêng → Reject predictions khi không chắc chắn  
→ Cascade failures prevention

### 3. Bridge Node Weighting
Weight topology edges theo beacon variance  
→ Emphasize transition zones

### 4. Dynamic Topology
Attention mechanism → Real-time graph adaptation  
→ Robust to occlusion/interference

## References

- **BLE Indoor Positioning**: WiFi/BLE fingerprinting techniques
- **Hierarchical Classification**: Coarse-to-fine location prediction
- **Graph Attention Networks**: Veličković et al., ICLR 2018
- **Differential Entropy**: Cover & Thomas, "Elements of Information Theory"

---

**Tác giả**: ABC Challenge 2026  
**Ngày tạo**: December 27, 2025  
**Version**: 2.0 (Post-VAR fixes)
