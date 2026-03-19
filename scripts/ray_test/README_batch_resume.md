# 批量 OCR 推理脚本 - 支持断点恢复

支持从 JSONL 文件读取图片路径，进行批处理 OCR 推理，支持断点恢复功能。

## 主要功能

1. **批处理**：支持按批次处理大量图片（默认每批 100 万张）
2. **断点恢复**：自动记录处理进度，支持中断后继续
3. **智能去重**：检查 actor jsonl 文件，跳过已处理的图片
4. **负载均衡**：将图片均匀分配到多个 Actor
5. **进度追踪**：实时显示处理进度和统计信息

## 使用方法

### 基本用法

```bash
python test_paddle_ocr_batch_resume.py \
    --input_jsonl /path/to/images.jsonl \
    --output_dir /path/to/output \
    --num_actors 10
```

### 完整参数

```bash
python test_paddle_ocr_batch_resume.py \
    --input_jsonl /path/to/images.jsonl \
    --image_field image_path \
    --output_dir /path/to/output \
    --batch_size 1000000 \
    --num_actors 10 \
    --device gpu \
    --save_image \
    --save_json
```

## 参数说明

### 必需参数

- `--input_jsonl`: 输入 JSONL 文件路径，每行包含一个图片路径
- `--output_dir`: 输出目录路径

### 可选参数

- `--image_field`: JSONL 中图片路径的字段名（默认：`image_path`）
- `--batch_size`: 每批处理的图片数量（默认：1,000,000）
- `--start_batch`: 指定从第几个 batch 开始（用于手动恢复，默认自动）
- `--num_actors`: Actor 数量（默认：10）
- `--device`: 设备类型，`gpu` 或 `cpu`（默认：`gpu`）
- `--paddlex_config`: PaddleOCR 配置文件路径
- `--paddlex_home`: PADDLEX_HOME 环境变量路径
- `--save_image`: 是否保存标注后的图片
- `--save_json`: 是否保存 JSON 结果

## 输入 JSONL 格式

### 示例 1：简单格式

```json
{"image_path": "/path/to/image1.jpg"}
{"image_path": "/path/to/image2.jpg"}
{"image_path": "/path/to/image3.jpg"}
```

### 示例 2：自定义字段

如果图片路径在不同字段（如 `img`），使用 `--image_field img`：

```json
{"img": "/path/to/image1.jpg", "id": "001"}
{"img": "/path/to/image2.jpg", "id": "002"}
```

## 输出说明

### 1. Actor JSONL 文件

每个 Actor 生成独立的 jsonl 文件：
- `actor_0.jsonl`
- `actor_1.jsonl`
- ...
- `actor_9.jsonl`

每行格式：
```json
{"original_image": "/path/to/image.jpg", "success": true, "result": {...}}
```

### 2. 元数据文件

`batch_metadata.json` 记录处理进度：

```json
{
  "total_batches": 10,
  "current_batch": 5,
  "completed_batches": [0, 1, 2, 3, 4],
  "total_images": 10000000,
  "processed_images": 5000000,
  "start_time": 1234567890.123
}
```

## 断点恢复机制

### 自动恢复

脚本会自动检测：
1. 读取 `batch_metadata.json` 获取上次进度
2. 扫描所有 `actor_*.jsonl` 文件获取已处理图片
3. 跳过已完成的批次和已处理的图片
4. 从上次中断点继续

### 手动指定起始批次

```bash
python test_paddle_ocr_batch_resume.py \
    --input_jsonl images.jsonl \
    --output_dir output \
    --start_batch 5  # 从第 5 批开始
```

## 工作流程

```
1. 读取 JSONL → 获取所有图片路径
                ↓
2. 分批处理 → 每批 100 万张（可配置）
                ↓
3. 检查进度 → 从 meta 文件和 actor jsonl 恢复
                ↓
4. 处理批次 → 轮询分配给 Actors
                ↓
5. 记录结果 → 更新 meta 文件和 actor jsonl
                ↓
6. 下一批次 → 重复步骤 4-5
```

## 使用场景

### 场景 1：首次运行大规模数据

```bash
# 处理 500 万张图片
python test_paddle_ocr_batch_resume.py \
    --input_jsonl images_5M.jsonl \
    --output_dir output_5M \
    --batch_size 1000000 \
    --num_actors 20
```

### 场景 2：中断后恢复

```bash
# 自动从上次中断点恢复
python test_paddle_ocr_batch_resume.py \
    --input_jsonl images_5M.jsonl \
    --output_dir output_5M \
    --num_actors 20
```

### 场景 3：只处理特定批次

```bash
# 只处理第 3 批（跳过前 2 批）
python test_paddle_ocr_batch_resume.py \
    --input_jsonl images_5M.jsonl \
    --output_dir output_5M \
    --start_batch 3 \
    --num_actors 20
```

## 监控进度

### 实时日志

脚本会显示详细进度：
```
Processing Batch 2
  Total images in batch: 1,000,000
  Already processed: 100,000
  Need to process: 900,000
...
  Progress: 100,000/900,000 (11.1%)
  Progress: 200,000/900,000 (22.2%)
```

### 查看元数据

```bash
cat output_dir/batch_metadata.json
```

### 统计 Actor 输出

```bash
wc -l output_dir/actor_*.jsonl
```

## 注意事项

1. **内存管理**：默认批次大小为 100 万，如果内存不足可以减小
2. **并发控制**：Actor 数量建议不超过 GPU 数量的 2 倍
3. **磁盘空间**：确保输出目录有足够空间存储 jsonl 文件
4. **断点恢复**：不要删除 `batch_metadata.json` 和 `actor_*.jsonl` 文件

## 故障排查

### 如果进度不正确

1. 检查 `batch_metadata.json` 文件
2. 统计 `actor_*.jsonl` 文件行数
3. 手动指定 `--start_batch` 重新开始

### 如果需要重新开始

```bash
# 删除所有输出文件
rm -rf output_dir/*

# 重新运行
python test_paddle_ocr_batch_resume.py ...
```

