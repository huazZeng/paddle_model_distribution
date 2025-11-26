synthetic-data-project/
├── README.md
├── pyproject.toml / requirements.txt
├── configs/
│   ├── base.yaml
│   ├── preprocess.yaml
│   ├── prelabel.yaml
│   ├── qa.yaml
│   └── ray_cluster.yaml              # Ray 集群配置（可选）
├── data/
│   ├── raw/
│   ├── interim/
│   │   ├── preprocessed/
│   │   ├── prelabelled/
│   │   └── qa_results/
│   ├── synthetic/
│   └── logs/
├── src/
│   ├── common/                       # 公共工具 & 类型
│   │   ├── __init__.py
│   │   ├── schemas.py
│   │   ├── io_utils.py
│   │   ├── config.py
│   │   └── logging_utils.py
│   │
│   ├── ray_app/                      # 与 Ray 强相关的封装
│   │   ├── __init__.py
│   │   ├── ray_init.py              # ray.init 封装、集群连接
│   │   ├── ray_utils.py             # 通用 @ray.remote 工具
│   │   ├── pipelines/               # 用 Ray 组织的流水线
│   │   │   ├── __init__.py
│   │   │   ├── preprocess_pipeline.py
│   │   │   ├── prelabel_pipeline.py
│   │   │   ├── qa_pipeline.py
│   │   │   └── full_pipeline.py     # 一键：预处理→预标注→QA
│   │   └── actors/                  # 如需长生命周期的 Ray Actor
│   │       ├── __init__.py
│   │       ├── model_actor.py       # 模型/LLM 推理 Actor
│   │       └── qa_actor.py          # QA 统计/聚合 Actor
│   │
│   ├── preprocessing/               # 预处理模块（纯函数 + Ray 任务）
│   │   ├── __init__.py
│   │   ├── ops.py                   # 纯函数：清洗、标准化等
│   │   ├── tasks.py                 # @ray.remote 的预处理任务
│   │   └── partitioner.py           # 数据分片逻辑（按行、按文件）
│   │
│   ├── prelabel/                    # 预标注/合成模块
│   │   ├── __init__.py
│   │   ├── rules.py                 # 规则打标
│   │   ├── model_infer.py           # 调模型/服务打标
│   │   ├── synth_templates.py       # 合成模板/模式
│   │   └── tasks.py                 # @ray.remote 的预标注/合成任务
│   │
│   ├── qa/                          # QA 模块
│   │   ├── __init__.py
│   │   ├── rules.py                 # 规则检查（长度、异常等）
│   │   ├── metrics.py               # 统计指标、打分
│   │   ├── reporters.py             # 生成报告（json/csv/markdown）
│   │   └── tasks.py                 # @ray.remote 的 QA 任务
│   │
│   └── cli/                         # 命令行入口（本地 / Ray 都能调）
│       ├── __init__.py
│       ├── run_preprocess.py        # python -m src.cli.run_preprocess
│       ├── run_prelabel.py
│       ├── run_qa.py
│       └── run_full_pipeline.py     # 调 Ray full_pipeline
│
└── scripts/
    ├── run_local.sh                 # 本地串行/多进程跑
    ├── run_ray_local.sh             # 本机 ray.init()
    └── run_ray_cluster.sh           # 集群模式（读取 ray_cluster.yaml）
