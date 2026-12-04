# SpatialMem

Tool-augmented spatial reasoning with **hierarchical reasoning-bank memory**, built on top of
[SpaceTools](https://github.com/spacetools/SpaceTools).

**[中文](#中文) | [English](#english)**

---

## 中文

### 简介

本仓库将原先散落在 `~/zzn/project/SpaceTools-Toolshed` 的代码整理为一个自包含项目：工具库、
研究流水线、配置、安装脚本、数据集，以及训练好的记忆库。项目基于
[SpaceTools](https://github.com/spacetools/SpaceTools)。

- **`toolshed/`** — 工具服务库（以 `pip install -e .` 安装）。
- **`pipeline/`** — 研究流水线：运行工具 agent、记录评测信号、归纳
  `Scene → QuestionType → Object → entries` 的层次记忆库，并在推理时注入最优已确认轨迹。
- **`configs/`** — 工具服务 JSON 配置（`vision_our*.json` 等）。
- **`install_tools/`** — 各工具 conda 环境安装脚本。
- **`third_party/`** — 内置的工具源码仓库（`GroundingDINO`、`UniDepth`、`WildDet3D`、
  `ovmono3d`、`Bunny`、`apex`）。
- **`data/`** — 流水线使用的数据集（`v3_test`、`v3_train`、`qspatialplus_test`）。
- **`result_train/`** — 预训练的记忆库（`*_memories_reasoningbank/hierarchy.json`）。

> 模型权重**不随仓库提供**，通过绝对路径引用（如 `/hpc2hdd/home/mpeng885/zzn_data/...`），
> 见 `configs/vision_our*.json`。

### 目录结构

```
SpatialMem/
├── toolshed/                 # 工具服务库  (pip install -e .)
├── configs/                  # 工具服务配置
├── install_tools/            # conda 环境安装脚本
├── pipeline/                 # 研究流水线（agent + 记忆）
│   ├── pipeline_memory.py             # 单 agent 入口（演化 + 冻结记忆）
│   ├── agentic_qspatialplus_memory.py # agent 循环、评测信号、记忆检索/注入
│   ├── memory_hierarchy.py            # 层次记忆库读写
│   ├── induce_memory.py               # 记忆归纳（criteria: gt / autoeval / llm_judge）
│   ├── induce_scaling.py  pipeline_scaling.py
│   ├── evaluate/  prompts/  utils/  static/
│   └── run_*.sh                       # 按数据集/模式的批处理脚本
├── third_party/              # GroundingDINO, UniDepth, WildDet3D, ovmono3d, Bunny, apex
├── data/                     # v3_test/, v3_train/, qspatialplus_test/
└── result_train/             # 训练好的层次记忆库
```

### 前置要求

| 项 | 要求 |
|----|------|
| 操作系统 | Linux（Ubuntu 20.04/22.04 测试过） |
| Python | **3.10** |
| Conda | Miniconda / Anaconda |
| CUDA | 11.8+（视觉工具需要 GPU） |
| GPU | 建议 ≥40 GB 显存/卡；`configs/vision_our.json` 按 GPU 分数切分各工具 |
| 磁盘 | 模型权重约 30 GB（首次运行自动下载），数据集另算 |

> 纯 CPU 工具（`code_executor`、`calculator` 等）无需 GPU，可先跑最小示例验证安装。

### 环境安装

> **核心原则**：所有环境使用**相同 Python 版本**（3.10）和 **Ray 版本**（2.47.1）；
> 每个工具环境都能 `import toolshed`（`pip install -e .`）。

#### 1. 基础环境

```bash
conda create -n toolshed python==3.10 -y
conda activate toolshed

cd ~/zzn/project/SpatialMem
pip install -e .
```

`pip install -e .` 会读取仓库根的 `pyproject.toml`，安装 `ray[default]==2.47.1`、`numpy>=2.0.0`、
`openai`、`fastapi`、`uvicorn` 等依赖，并把 `toolshed` 以 editable 方式装进当前环境。

> ⚠️ 若之前从旧目录（`SpaceTools-Toolshed`）装过 editable 版，务必在 `SpatialMem` 里重新
> `pip install -e .`，让 egg-link 指向新的 `SpatialMem/toolshed`。

验证：

```bash
python -c "import ray, toolshed; print(ray.__version__, toolshed.__file__)"
```

#### 2. 工具环境

视觉工具依赖经常互相冲突（尤其 `torch` / `numpy`），因此每个工具单独一个 conda 环境。

**方式 A：自动脚本（有安装脚本的工具）**

```bash
conda activate toolshed                     # 必须在基础环境中执行
cd ~/zzn/project/SpatialMem

# 语法: source install_tools/setup_tool_env.sh <环境名> <工具名>
source install_tools/setup_tool_env.sh tool_vlm       vlm
source install_tools/setup_tool_env.sh tool_depth     depth
source install_tools/setup_tool_env.sh tool_sam2      sam2
source install_tools/setup_tool_env.sh tool_bbox      bbox
source install_tools/setup_tool_env.sh tool_roborefer roborefer
source install_tools/setup_tool_env.sh tool_graspgen  graspgen
```

该脚本依次：用 `create_tool_env.sh` 建 **Python + Ray 版本一致**的空白环境 → `pip install -e .`
→ 调用 `install_tools/tool_scripts/install_<tool>.sh` 装该工具依赖（部分会提示下载 checkpoint）。

**方式 B：手动（无安装脚本的工具）**

对 `qwenvl / sam3 / moge / unidepth / grounding_dino / wilddet3d / ovmono3d`，用
`create_tool_env.sh` 建空白环境后手动装依赖（这些正是 `configs/vision_our.json` 用到的工具）：

```bash
conda activate toolshed

source install_tools/create_tool_env.sh tool_qwenvl
pip install -e .
pip install -r install_tools/requirements/tool-qwenvl.txt

source install_tools/create_tool_env.sh tool_sam3
pip install -e .
pip install -r install_tools/requirements/tool-sam3.txt

source install_tools/create_tool_env.sh tool_moge
pip install -e .
pip install git+https://github.com/microsoft/MoGe.git

source install_tools/create_tool_env.sh tool_grounding_dino
pip install -e .
pip install -r install_tools/requirements/tool-grounding_dino.txt

source install_tools/create_tool_env.sh tool_unidepth
pip install -e .
pip install -r install_tools/requirements/tool-unidepth.txt

source install_tools/create_tool_env.sh tool_wilddet3d
pip install -e .
pip install -r install_tools/requirements/tool-wilddet3d.txt

source install_tools/create_tool_env.sh tool_ovmono3d
pip install -e .
pip install numpy\>=2.0.0
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu118
pip install git+https://github.com/IDEA-Research/GroundingDINO.git --no-build-isolation
pip install git+https://github.com/yaojin17/detectron2.git --no-build-isolation
```

**各工具环境速查表**

| 环境名 | 对应工具 | 依赖文件 / 安装方式 | 备注 |
|--------|----------|---------------------|------|
| `tool_qwenvl` | Qwen-VL | `requirements/tool-qwenvl.txt` | 手动 |
| `tool_vlm` | Molmo / vision_ops / metric_ops | `requirements/tool-vlm.txt` | 自动 `vlm` |
| `tool_grounding_dino` | GroundingDINO | `requirements/tool-grounding_dino.txt` | 手动，需 `third_party/GroundingDINO` |
| `tool_sam2` | SAM2 | `requirements/tool-sam2.txt` | 自动 `sam2` |
| `tool_sam3` | SAM3 | `requirements/tool-sam3.txt` | 手动 |
| `tool_moge` | MoGe 深度 | `git+https://github.com/microsoft/MoGe.git` | 手动 |
| `tool_unidepth` | UniDepth | `requirements/tool-unidepth.txt` | 手动 |
| `tool_depth` | DepthPro | `requirements/tool-depth.txt` | 自动 `depth`，需下载 `depth_pro.pt` |
| `tool_bbox` | 点云包围盒 | `requirements/tool-bbox.txt` | 自动 `bbox` |
| `tool_ovmono3d` | OVMono3D | 见方式 B | 手动 |
| `tool_wilddet3d` | WildDet3D | `requirements/tool-wilddet3d.txt` | 手动 |
| `tool_roborefer` | RoboRefer | `requirements/tool-roborefer.txt` | 自动 `roborefer`，~16 GB checkpoint |
| `tool_graspgen` | GraspGen | `requirements/tool-graspgen.txt` | 自动 `graspgen` |
| `toolshed` | 基础环境 / code_executor | `pip install -e .` | 基础 |

> `configs/vision_our.json` 通过 `"conda_env"` 字段引用上述环境名；若改环境名需同步改 config。

#### 3. 模型权重（Checkpoints）

模型权重不随仓库提供，`configs/*.json` 用**绝对路径**引用：

| 依赖 | 示例路径 |
|------|----------|
| Qwen3-VL | `/hpc2hdd/home/mpeng885/zzn_data/model/Qwen3-VL-8B-Instruct` |
| Molmo | `/hpc2hdd/home/mpeng885/zzn_data/model/Molmo-7B-D-0924` |
| BERT（GroundingDINO 文本编码器） | `/hpc2hdd/home/mpeng885/zzn_data/model/bert-base-uncased` |
| SAM3 | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/sam3/sam3.pt` |
| MoGe | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/moge-2-vitl-normal/model.pt` |
| UniDepth | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/unidepth` |
| DepthPro | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/depth_pro/depth_pro.pt` |
| WildDet3D | `/hpc2hdd/home/mpeng885/zzn_data/model/wilddet3d/wilddet3d_alldata_all_prompt_v1.0.pt` |
| LingBot Depth | `/hpc2hdd/home/mpeng885/zzn_data/model/lingbot-depth-postrain-dc-vitl14/model.pt` |
| GroundingDINO 权重 | `SpatialMem/third_party/GroundingDINO/weights/groundingdino_swint_ogc.pth` |

> 换机器时把这些权重放到新路径，并用 `sed` 更新 `configs/vision_our*.json` 的绝对路径。
> 一键检查所有路径是否存在：
> ```bash
> python - <<'PY'
> import json, os
> cfg = json.load(open("configs/vision_our.json"))
> for tool, tc in cfg.items():
>     for k, v in tc.get("args", {}).items():
>         if isinstance(v, str) and v.startswith("/"):
>             print(("OK  " if os.path.exists(v) else "MISS"), tool, k, v)
> PY
> ```

#### 4. 环境变量 / API Key

```bash
cd ~/zzn/project/SpatialMem
cp .env.example .env
# 编辑 .env，填入你的网关 key
set -a; source .env; set +a
```

`.env` 已加入 `.gitignore`，**不要提交真实密钥**。脚本里硬编码的 key 也已改为读取
`OPENAI_API_KEY` 环境变量。主要变量：

| 变量 | 用途 |
|------|------|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | 主 LLM 网关 |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` | Anthropic 网关 |
| `ZHIPUAI_API_KEY` / `DEEPSEEK_API_KEY` | 其它模型（induce/eval 可能用到） |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | 记忆检索的 embedding |

#### 5. 验证安装

```bash
conda activate toolshed
cd ~/zzn/project/SpatialMem/pipeline

python -c "import memory_hierarchy, prompts.memory_instruction, utils.clients"
python -c "import agentic_qspatialplus_memory, pipeline_memory"
python pipeline_memory.py --help
```

最小工具示例（无需视觉模型）：

```python
from toolshed import start_toolkit, get_toolkit

handle = start_toolkit({"calculator": {"resources": {"num_cpus": 1, "num_gpus": 0}}})
toolkit = get_toolkit()
print(toolkit.calculator.add(4, 5).value)   # 期望: 9
```

### 数据集

`data/` 包含流水线使用的数据集，只需以下这些（已被 git 忽略）：

| 路径 | 用途 |
|------|------|
| `data/v3_test/{INDOOR_OS,INDOOR_OO,INDOOR_OC,OUTDOOR_OS,OUTDOOR_OO,OUTDOOR_OC}/` | 评测切分（`annotations.json`、`baseline_annotations.json`、`images/`） |
| `data/v3_train/` | 用于记忆归纳的训练切分 |
| `data/qspatialplus_test/` | Q-Spatial+ 标注 + 图像 |

### 运行

`pipeline/` 下的批处理脚本：

| 脚本 | 模式 |
|------|------|
| `run_pipeline_no_scaling_our_train.sh` | 在训练切分上构建/演化层次记忆 |
| `run_pipeline_no_scaling_our_infer.sh` | **推理**——加载冻结的训练记忆，注入 top-k 已确认轨迹 |
| `run_pipeline_no_scaling_our_infer_no_memory.sh` | 无记忆消融 |
| `run_pipeline_no_scaling_our_infer_case_study.sh` | case-study 导出 |
| `run_pipeline_scaling_our.sh` | 多 trial scaling 运行 |

所有脚本都相对仓库根：先 `cd` 到 `pipeline/`，读 `../data/`、`../configs/`，结果写到
`pipeline/result_infer*/`。示例：

```bash
conda activate toolshed
cd ~/zzn/project/SpatialMem
set -a; source .env; set +a
bash pipeline/run_pipeline_no_scaling_our_infer.sh
```

> `run_pipeline_no_scaling_our_infer.sh` 默认 `CUDA_VISIBLE_DEVICES="4,5"`，按需修改。

单次运行（Python）：

```bash
cd pipeline
python pipeline_memory.py \
    --data-root ../data/v3_test/INDOOR_OS \
    --output_dir ./result_infer_topk/demo \
    --hierarchy-memory-path ../result_train/gpt-5.4-nano_pipeline_no_scaling_INDOOR_OS_memories_reasoningbank/hierarchy.json \
    --freeze-memory \
    --config ../configs/vision_our.json \
    --eval-primary a1 \
    --agent-model gpt-5.4-nano-2026-03-17 \
    --criteria gt \
    --memory_mode reasoningbank \
    --memory-top-k 4
```

`pipeline_memory.py` 只起**一个** agent 进程（视觉/工具模型只加载一次）；演化时原地调用
`induce_memory`，加 `--no-pipeline-evolve` 时则对每个 item 调用
`evaluate_qspatial_trajectory.py`（消融）。

### 常见问题 / 已知冲突

| 问题 | 说明 / 处理 |
|------|-------------|
| `numpy` 冲突 | `tool_depth`（ml-depth-pro）需要 `numpy<2.0.0`，与基础的 `numpy>=2.0.0` 冲突 → 必须放独立环境。 |
| `torch` 版本 | 不同工具用不同 CUDA 轮子（cu118 / cu121 / cu124），按各 requirements 文件的 `--index-url` 装。 |
| Python / Ray 版本不一致 | 会导致 Ray 序列化失败 → 始终用 `create_tool_env.sh` 建环境以自动对齐版本。 |
| GroundingDINO / detectron2 编译失败 | 用 `--no-build-isolation` 安装；若失败先 `pip install ninja`。 |
| editable 指向旧目录 | 若 `import toolshed` 指向 `SpaceTools-Toolshed/...`，在对应环境重新 `pip install -e .`。 |
| 首次启动很慢 | 视觉工具首次会下载 HuggingFace 权重（~30 GB），之后走缓存。 |
| `run.sh` 参数过时 | `pipeline/run.sh` 用的是旧参数（`--memory-dir`），请改用 `run_pipeline_no_scaling_*.sh`。 |

### 引用

```bibtex
@misc{chen2025spacetoolstoolaugmentedspatialreasoning,
    title={SpaceTools: Tool-Augmented Spatial Reasoning via Double Interactive RL},
    author={Siyi Chen and Mikaela Angelina Uy and Chan Hee Song and Faisal Ladhak and
            Adithyavairavan Murali and Qing Qu and Stan Birchfield and Valts Blukis and Jonathan Tremblay},
    year={2025},
    eprint={2512.04069},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2512.04069}
}
```

---

## English

### Overview

This repository consolidates the code previously scattered across
`~/zzn/project/SpaceTools-Toolshed` into a self-contained project: the tool library, the research
pipeline, configs, install scripts, datasets, and pre-built memory banks. It is built on top of
[SpaceTools](https://github.com/spacetools/SpaceTools).

- **`toolshed/`** — the tool-server library (installed with `pip install -e .`).
- **`pipeline/`** — research pipeline: runs the tool agent, records evaluation signals, induces a
  hierarchical `Scene → QuestionType → Object → entries` memory bank, and injects the best
  confirmed trajectories at inference time.
- **`configs/`** — tool-server JSON configs (`vision_our*.json`, etc.).
- **`install_tools/`** — per-tool conda environment setup scripts.
- **`third_party/`** — vendored tool source repos (`GroundingDINO`, `UniDepth`, `WildDet3D`,
  `ovmono3d`, `Bunny`, `apex`).
- **`data/`** — the datasets the pipeline reads (`v3_test`, `v3_train`, `qspatialplus_test`).
- **`result_train/`** — pre-built trained memory banks (`*_memories_reasoningbank/hierarchy.json`).

> Model weights are **not** vendored; they are referenced by absolute path (e.g.
> `/hpc2hdd/home/mpeng885/zzn_data/...`), see `configs/vision_our*.json`.

### Repository layout

```
SpatialMem/
├── toolshed/                 # tool-server library  (pip install -e .)
├── configs/                  # tool-server configs
├── install_tools/            # conda env setup scripts
├── pipeline/                 # research pipeline (agent + memory)
│   ├── pipeline_memory.py             # single-agent entry point (evolving + frozen memory)
│   ├── agentic_qspatialplus_memory.py # agent loop, eval signals, memory retrieval/injection
│   ├── memory_hierarchy.py            # hierarchical memory bank IO
│   ├── induce_memory.py               # memory induction (criteria: gt / autoeval / llm_judge)
│   ├── induce_scaling.py  pipeline_scaling.py
│   ├── evaluate/  prompts/  utils/  static/
│   └── run_*.sh                       # batch driver scripts per dataset / mode
├── third_party/              # GroundingDINO, UniDepth, WildDet3D, ovmono3d, Bunny, apex
├── data/                     # v3_test/, v3_train/, qspatialplus_test/
└── result_train/             # trained hierarchy memories
```

### Prerequisites

| Requirement | Details |
|-------------|---------|
| OS | Linux (tested on Ubuntu 20.04/22.04) |
| Python | **3.10** |
| Conda | Miniconda / Anaconda |
| CUDA | 11.8+ (GPU tools) |
| GPU | ≥40 GB VRAM per card recommended; `configs/vision_our.json` splits per-tool GPU fractions across devices |
| Disk | ~30 GB for model weights (downloaded on first launch), plus datasets |

> CPU-only tools (`code_executor`, `calculator`, …) work without a GPU — run the minimal example
> first to verify the installation.

### Installation

> **Rule of thumb**: every environment must use the **same Python version** (3.10) and
> **Ray version** (2.47.1), and must be able to `import toolshed` (`pip install -e .`).

#### 1. Base environment

```bash
conda create -n toolshed python==3.10 -y
conda activate toolshed

cd ~/zzn/project/SpatialMem
pip install -e .
```

`pip install -e .` reads the root `pyproject.toml` and installs `ray[default]==2.47.1`,
`numpy>=2.0.0`, `openai`, `fastapi`, `uvicorn`, etc., and installs `toolshed` in editable mode.

> ⚠️ If you previously installed an editable copy from the old directory
> (`SpaceTools-Toolshed`), re-run `pip install -e .` from `SpatialMem` so the egg-link points to
> the new `SpatialMem/toolshed`.

Verify:

```bash
python -c "import ray, toolshed; print(ray.__version__, toolshed.__file__)"
```

#### 2. Tool environments

Vision-tool dependencies often conflict (especially `torch` / `numpy`), so each tool lives in its
own conda env.

**Option A: automated script (tools with install scripts)**

```bash
conda activate toolshed                     # must run from the base env
cd ~/zzn/project/SpatialMem

# Usage: source install_tools/setup_tool_env.sh <env_name> <tool_name>
source install_tools/setup_tool_env.sh tool_vlm       vlm
source install_tools/setup_tool_env.sh tool_depth     depth
source install_tools/setup_tool_env.sh tool_sam2      sam2
source install_tools/setup_tool_env.sh tool_bbox      bbox
source install_tools/setup_tool_env.sh tool_roborefer roborefer
source install_tools/setup_tool_env.sh tool_graspgen  graspgen
```

The script: creates a blank env with **matching Python + Ray** (via `create_tool_env.sh`) →
`pip install -e .` → runs `install_tools/tool_scripts/install_<tool>.sh` (some prompt for
checkpoint download locations).

**Option B: manual (tools without install scripts)**

For `qwenvl / sam3 / moge / unidepth / grounding_dino / wilddet3d / ovmono3d`, create a blank env
with `create_tool_env.sh`, then install deps manually (these are exactly the tools referenced by
`configs/vision_our.json`):

```bash
conda activate toolshed

source install_tools/create_tool_env.sh tool_qwenvl
pip install -e .
pip install -r install_tools/requirements/tool-qwenvl.txt

source install_tools/create_tool_env.sh tool_sam3
pip install -e .
pip install -r install_tools/requirements/tool-sam3.txt

source install_tools/create_tool_env.sh tool_moge
pip install -e .
pip install git+https://github.com/microsoft/MoGe.git

source install_tools/create_tool_env.sh tool_grounding_dino
pip install -e .
pip install -r install_tools/requirements/tool-grounding_dino.txt

source install_tools/create_tool_env.sh tool_unidepth
pip install -e .
pip install -r install_tools/requirements/tool-unidepth.txt

source install_tools/create_tool_env.sh tool_wilddet3d
pip install -e .
pip install -r install_tools/requirements/tool-wilddet3d.txt

source install_tools/create_tool_env.sh tool_ovmono3d
pip install -e .
pip install numpy\>=2.0.0
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu118
pip install git+https://github.com/IDEA-Research/GroundingDINO.git --no-build-isolation
pip install git+https://github.com/yaojin17/detectron2.git --no-build-isolation
```

**Tool environment cheat-sheet**

| Env | Tool | Deps file / install | Notes |
|-----|------|---------------------|-------|
| `tool_qwenvl` | Qwen-VL | `requirements/tool-qwenvl.txt` | manual |
| `tool_vlm` | Molmo / vision_ops / metric_ops | `requirements/tool-vlm.txt` | auto `vlm` |
| `tool_grounding_dino` | GroundingDINO | `requirements/tool-grounding_dino.txt` | manual, needs `third_party/GroundingDINO` |
| `tool_sam2` | SAM2 | `requirements/tool-sam2.txt` | auto `sam2` |
| `tool_sam3` | SAM3 | `requirements/tool-sam3.txt` | manual |
| `tool_moge` | MoGe depth | `git+https://github.com/microsoft/MoGe.git` | manual |
| `tool_unidepth` | UniDepth | `requirements/tool-unidepth.txt` | manual |
| `tool_depth` | DepthPro | `requirements/tool-depth.txt` | auto `depth`, downloads `depth_pro.pt` |
| `tool_bbox` | point-cloud bbox | `requirements/tool-bbox.txt` | auto `bbox` |
| `tool_ovmono3d` | OVMono3D | see Option B | manual |
| `tool_wilddet3d` | WildDet3D | `requirements/tool-wilddet3d.txt` | manual |
| `tool_roborefer` | RoboRefer | `requirements/tool-roborefer.txt` | auto `roborefer`, ~16 GB checkpoint |
| `tool_graspgen` | GraspGen | `requirements/tool-graspgen.txt` | auto `graspgen` |
| `toolshed` | base env / code_executor | `pip install -e .` | base |

> `configs/vision_our.json` references these names via the `"conda_env"` field; if you rename an
> env, update the config accordingly.

#### 3. Model checkpoints

Model weights are not vendored; `configs/*.json` reference them by **absolute path**:

| Dependency | Example path |
|------------|--------------|
| Qwen3-VL | `/hpc2hdd/home/mpeng885/zzn_data/model/Qwen3-VL-8B-Instruct` |
| Molmo | `/hpc2hdd/home/mpeng885/zzn_data/model/Molmo-7B-D-0924` |
| BERT (GroundingDINO text encoder) | `/hpc2hdd/home/mpeng885/zzn_data/model/bert-base-uncased` |
| SAM3 | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/sam3/sam3.pt` |
| MoGe | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/moge-2-vitl-normal/model.pt` |
| UniDepth | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/unidepth` |
| DepthPro | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/depth_pro/depth_pro.pt` |
| WildDet3D | `/hpc2hdd/home/mpeng885/zzn_data/model/wilddet3d/wilddet3d_alldata_all_prompt_v1.0.pt` |
| LingBot Depth | `/hpc2hdd/home/mpeng885/zzn_data/model/lingbot-depth-postrain-dc-vitl14/model.pt` |
| GroundingDINO weights | `SpatialMem/third_party/GroundingDINO/weights/groundingdino_swint_ogc.pth` |

> To move machines, place the weights under a new root and `sed` the absolute paths in
> `configs/vision_our*.json`. Check that every path exists:
> ```bash
> python - <<'PY'
> import json, os
> cfg = json.load(open("configs/vision_our.json"))
> for tool, tc in cfg.items():
>     for k, v in tc.get("args", {}).items():
>         if isinstance(v, str) and v.startswith("/"):
>             print(("OK  " if os.path.exists(v) else "MISS"), tool, k, v)
> PY
> ```

#### 4. Environment variables / API keys

```bash
cd ~/zzn/project/SpatialMem
cp .env.example .env
# edit .env with your gateway keys
set -a; source .env; set +a
```

`.env` is git-ignored — **never commit real keys**. Hardcoded keys in scripts have been replaced
with the `OPENAI_API_KEY` env var. Main variables:

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | main LLM gateway |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` | Anthropic gateway |
| `ZHIPUAI_API_KEY` / `DEEPSEEK_API_KEY` | other models (used by induce/eval) |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | embedding for memory retrieval |

#### 5. Verify the installation

```bash
conda activate toolshed
cd ~/zzn/project/SpatialMem/pipeline

python -c "import memory_hierarchy, prompts.memory_instruction, utils.clients"
python -c "import agentic_qspatialplus_memory, pipeline_memory"
python pipeline_memory.py --help
```

Minimal tool example (no vision models needed):

```python
from toolshed import start_toolkit, get_toolkit

handle = start_toolkit({"calculator": {"resources": {"num_cpus": 1, "num_gpus": 0}}})
toolkit = get_toolkit()
print(toolkit.calculator.add(4, 5).value)   # -> 9
```

### Datasets

`data/` contains the datasets the pipeline reads. Only these are needed (git-ignored):

| Path | Purpose |
|------|---------|
| `data/v3_test/{INDOOR_OS,INDOOR_OO,INDOOR_OC,OUTDOOR_OS,OUTDOOR_OO,OUTDOOR_OC}/` | evaluation splits (`annotations.json`, `baseline_annotations.json`, `images/`) |
| `data/v3_train/` | train splits for memory induction |
| `data/qspatialplus_test/` | Q-Spatial+ annotations + images |

### Running

Batch driver scripts in `pipeline/`:

| Script | Mode |
|--------|------|
| `run_pipeline_no_scaling_our_train.sh` | build / evolve the hierarchy memory on train splits |
| `run_pipeline_no_scaling_our_infer.sh` | **inference** — load a frozen train memory, inject top-k confirmed trajectories |
| `run_pipeline_no_scaling_our_infer_no_memory.sh` | ablation without memory |
| `run_pipeline_no_scaling_our_infer_case_study.sh` | case-study dumps |
| `run_pipeline_scaling_our.sh` | multi-trial scaling runs |

All scripts are relative to the repo root: they `cd` into `pipeline/`, read `../data/`,
`../configs/`, and write results under `pipeline/result_infer*/`. Example:

```bash
conda activate toolshed
cd ~/zzn/project/SpatialMem
set -a; source .env; set +a
bash pipeline/run_pipeline_no_scaling_our_infer.sh
```

> `run_pipeline_no_scaling_our_infer.sh` sets `CUDA_VISIBLE_DEVICES="4,5"` by default.

Single run (Python):

```bash
cd pipeline
python pipeline_memory.py \
    --data-root ../data/v3_test/INDOOR_OS \
    --output_dir ./result_infer_topk/demo \
    --hierarchy-memory-path ../result_train/gpt-5.4-nano_pipeline_no_scaling_INDOOR_OS_memories_reasoningbank/hierarchy.json \
    --freeze-memory \
    --config ../configs/vision_our.json \
    --eval-primary a1 \
    --agent-model gpt-5.4-nano-2026-03-17 \
    --criteria gt \
    --memory_mode reasoningbank \
    --memory-top-k 4
```

`pipeline_memory.py` spawns **one** agent process (vision/tool models load once) and, when
evolving, runs `induce_memory` in-place; with `--no-pipeline-evolve` it runs
`evaluate_qspatial_trajectory.py` per item instead (ablation).

### Troubleshooting / known conflicts

| Issue | Notes / fix |
|-------|-------------|
| `numpy` conflict | `tool_depth` (ml-depth-pro) needs `numpy<2.0.0`, conflicting with the base `numpy>=2.0.0` → keep it in a separate env. |
| `torch` version | different tools use different CUDA wheels (cu118 / cu121 / cu124); follow each requirements file's `--index-url`. |
| Python / Ray version mismatch | causes Ray serialization failures → always create envs via `create_tool_env.sh` to align versions. |
| GroundingDINO / detectron2 build fails | install with `--no-build-isolation`; if it still fails, `pip install ninja` first. |
| editable points to old dir | if `import toolshed` points to `SpaceTools-Toolshed/...`, re-run `pip install -e .` in that env. |
| slow first launch | vision tools download HuggingFace weights (~30 GB) on first use, then cache. |
| outdated `run.sh` | `pipeline/run.sh` uses old flags (`--memory-dir`); use `run_pipeline_no_scaling_*.sh` instead. |

### Citation

```bibtex
@misc{chen2025spacetoolstoolaugmentedspatialreasoning,
    title={SpaceTools: Tool-Augmented Spatial Reasoning via Double Interactive RL},
    author={Siyi Chen and Mikaela Angelina Uy and Chan Hee Song and Faisal Ladhak and
            Adithyavairavan Murali and Qing Qu and Stan Birchfield and Valts Blukis and Jonathan Tremblay},
    year={2025},
    eprint={2512.04069},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2512.04069}
}
```
