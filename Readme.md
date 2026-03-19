# paddle_ocr_pipeline

基于 **Ray** 部署 Paddle 相关模型的推理流水线仓库，支持分布式批处理与断点恢复。

## 支持的模型

| 模型 | 说明 |
|------|------|
| **PaddleOCR** | 文字检测与识别 |
| **pp_doclayout (PP-DocLayout)** | 文档版面分析（Layout Detection） |

## 项目结构概览

```
paddle_ocr_pipeline/
├── Readme.md
├── configs/                    # 配置文件（如 Ray 集群、任务参数等）
├── data/                       # 输入/输出数据目录
├── output/                     # 批处理结果输出
├── src/
│   ├── ray_app/                # Ray 相关封装
│   │   ├── actors/             # 长生命周期推理 Actor
│   │   │   ├── paddleocr_actor.py      # PaddleOCR Ray Actor
│   │   │   └── layout_detection_actor.py  # PP-DocLayout Ray Actor
│   │   ├── pipelines/          # Ray 流水线
│   │   └── tasks/              # Ray 远程任务
│   ├── prelabel/
│   │   └── paddleocr/          # PaddleOCR / 版面分析调用封装（如 LayoutProcessor）
│   ├── preprocessing/          # 预处理
│   ├── common/                 # 公共工具与配置
│   └── cli/                    # 命令行入口
└── scripts/
    ├── ray_test/               # Ray 批处理与断点恢复测试脚本
    │   ├── test_paddle_ocr_batch_resume.py      # PaddleOCR 批量推理 + 断点恢复
    │   ├── test_layout_detection_batch_resume.py  # 版面分析批量推理 + 断点恢复
    │   └── README_batch_resume.md               # 批处理使用说明
    ├── command_gen/            # 命令生成与过滤（如 paddle_ocr_filter）
    ├── data_collect/           # 数据收集（如无文字图片抽取）
    └── vis/                    # 可视化脚本
```

## 使用说明

- **PaddleOCR 批处理**：使用 `scripts/ray_test/test_paddle_ocr_batch_resume.py`，从 JSONL 读取图片路径，多 Actor 并行推理，支持断点恢复。
- **版面分析批处理**：使用 `scripts/ray_test/test_layout_detection_batch_resume.py`，同样支持大批量、多 Actor 与断点恢复。

详细参数与输入输出格式见 `scripts/ray_test/README_batch_resume.md`。

## 依赖与环境

- **Ray**：分布式调度与 Actor 管理
- **PaddlePaddle / PaddleX**：PaddleOCR、PP-DocLayout 等模型运行环境

需根据实际环境配置 `PADDLEX_HOME` 及 Ray 集群（可选）。
