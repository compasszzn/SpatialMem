# 环境安装指南 (Environment & Installation)

本文档说明如何为 **SpatialMem** 安装运行环境。整个系统基于 **Toolshed**（基于 Ray 的分布式工具服务框架），
每个视觉工具运行在**独立的 conda 环境**中，因为它们的依赖（尤其是 `torch` / `numpy` 版本）经常互相冲突。

> **核心原则**
> - 所有环境必须使用**完全相同的 Python 版本**（3.10）和 **Ray 版本**（2.47.1）。
> - `numpy` / `PIL` 的大版本只需在"作为工具输入输出被传递"的工具间保持一致。
> - 每个工具环境都必须能 `import toolshed`（`pip install -e .`）。

---

## 0. 前置要求

| 项 | 要求 |
|----|------|
| 操作系统 | Linux（Ubuntu 20.04/22.04 测试过） |
| Python | **3.10** |
| Conda | Miniconda / Anaconda |
| CUDA | 11.8+（视觉工具需要 GPU） |
| GPU | 建议 ≥40 GB 显存/卡；多卡更佳（`configs/vision_our.json` 按 GPU 分数切分工具） |
| 磁盘 | 模型权重约 30 GB（首次启动自动下载），数据集另算 |

> 纯 CPU 工具（`code_executor`、`calculator` 等）无需 GPU，可先跑最小示例验证安装。

---

## 1. 基础环境 (`toolshed`)

```bash
conda create -n toolshed python==3.10 -y
conda activate toolshed

cd ~/zzn/project/SpatialMem
pip install -e .
```

`pip install -e .` 会读取仓库根目录的 `pyproject.toml`，安装 `ray[default]==2.47.1`、`numpy>=2.0.0`、
`openai`、`fastapi`、`uvicorn` 等核心依赖，并把 `toolshed` 以 editable 方式装进当前环境。

> ⚠️ **如果你之前从旧目录（`SpaceTools-Toolshed`）装过 editable 版**，务必在 `SpatialMem`
> 里重新执行一次 `pip install -e .`，把 `.pth`/egg-link 指向新的 `SpatialMem/toolshed`。

验证：

```bash
python -c "import ray, toolshed; print(ray.__version__, toolshed.__file__)"
```

---

## 2. 工具环境

工具环境负责承载单独的视觉模型。有两种安装方式：**自动脚本**（推荐，对已有安装脚本的工具）和**手动**（对其余工具）。

### 2.1 自动方式（`setup_tool_env.sh`）

```bash
# 必须在 toolshed 基础环境中执行（脚本要读取当前 Python/Ray 版本）
conda activate toolshed
cd ~/zzn/project/SpatialMem

# 语法: source install_tools/setup_tool_env.sh <环境名> <工具名>
source install_tools/setup_tool_env.sh tool_vlm       vlm
source install_tools/setup_tool_env.sh tool_depth     depth
source install_tools/setup_tool_env.sh tool_sam2      sam2
source install_tools/setup_tool_env.sh tool_bbox      bbox
source install_tools/setup_tool_env.sh tool_roborefer roborefer
source install_tools/setup_tool_env.sh tool_graspgen  graspgen
```

该脚本会依次：
1. 用 `create_tool_env.sh` 创建 **Python + Ray 版本一致**的空白环境；
2. `pip install -e .` 安装 `toolshed`；
3. 调用 `install_tools/tool_scripts/install_<tool>.sh` 安装该工具依赖（部分会提示下载 checkpoint）。

> 脚本会提示选择 checkpoint 保存目录（默认 `SpatialMem/checkpoints`）。

### 2.2 手动方式（无安装脚本的工具）

对 `qwenvl / sam3 / moge / unidepth / grounding_dino / wilddet3d / ovmono3d`，用同样的
`create_tool_env.sh` 建空白环境，再手动装依赖（这些正是 `configs/vision_our.json` 用到的工具）：

```bash
conda activate toolshed

# 用 create_tool_env.sh 建一个 Python+Ray 版本匹配的空白环境并激活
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

### 2.3 各工具环境速查表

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
| `tool_ovmono3d` | OVMono3D | 见 2.2 手动步骤 | 手动 |
| `tool_wilddet3d` | WildDet3D | `requirements/tool-wilddet3d.txt` | 手动 |
| `tool_roborefer` | RoboRefer | `requirements/tool-roborefer.txt` | 自动 `roborefer`，~16 GB checkpoint |
| `tool_graspgen` | GraspGen | `requirements/tool-graspgen.txt` | 自动 `graspgen` |
| `toolshed` | 基础环境 / code_executor | `pip install -e .` | 基础 |

> `configs/vision_our.json` 里通过 `"conda_env"` 字段引用上述环境名。若你改了环境名，需要同步修改 config。

---

## 3. 模型权重（Checkpoints）

模型权重**不随仓库提供**，放在外部路径，`configs/*.json` 里用**绝对路径**引用：

| 依赖 | 示例路径 |
|------|----------|
| Qwen3-VL | `/hpc2hdd/home/mpeng885/zzn_data/model/Qwen3-VL-8B-Instruct` |
| Molmo | `/hpc2hdd/home/mpeng885/zzn_data/model/Molmo-7B-D-0924` |
| BERT (GroundingDINO 文本编码器) | `/hpc2hdd/home/mpeng885/zzn_data/model/bert-base-uncased` |
| SAM3 | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/sam3/sam3.pt` |
| MoGe | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/moge-2-vitl-normal/model.pt` |
| UniDepth | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/unidepth` |
| DepthPro | `/hpc2hdd/home/mpeng885/zzn_data/vlm/toolshed/depth_pro/depth_pro.pt` |
| WildDet3D | `/hpc2hdd/home/mpeng885/zzn_data/model/wilddet3d/wilddet3d_alldata_all_prompt_v1.0.pt` |
| LingBot Depth | `/hpc2hdd/home/mpeng885/zzn_data/model/lingbot-depth-postrain-dc-vitl14/model.pt` |
| GroundingDINO 权重 | `SpatialMem/third_party/GroundingDINO/weights/groundingdino_swint_ogc.pth` |

> 换机器时，把这些权重放到新路径，并 `sed` 更新 `configs/vision_our*.json` 里的绝对路径即可。
> 检查所有路径是否都存在：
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

---

## 4. 环境变量 / API Key

```bash
cd ~/zzn/project/SpatialMem
cp .env.example .env
# 编辑 .env，填入你的网关 key
set -a; source .env; set +a
```

`.env` 已在 `.gitignore` 中，**不要提交真实密钥**。脚本里硬编码的 key 也已改为读取
`OPENAI_API_KEY` 环境变量。主要变量：

| 变量 | 用途 |
|------|------|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | 主 LLM 网关 |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` | Anthropic 网关 |
| `ZHIPUAI_API_KEY` / `DEEPSEEK_API_KEY` | 其它模型（induce/eval 可能用到） |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | 记忆检索的 embedding |

---

## 5. 验证安装

### 5.1 基础导入检查

```bash
conda activate toolshed
cd ~/zzn/project/SpatialMem/pipeline

python -c "import memory_hierarchy, prompts.memory_instruction, utils.clients"
python -c "import agentic_qspatialplus_memory, pipeline_memory"
python pipeline_memory.py --help
```

### 5.2 最小工具示例（无需视觉模型）

```python
from toolshed import start_toolkit, get_toolkit

handle = start_toolkit({"calculator": {"resources": {"num_cpus": 1, "num_gpus": 0}}})
toolkit = get_toolkit()
print(toolkit.calculator.add(4, 5).value)   # 期望: 9
```

### 5.3 视觉工具冒烟测试（需 GPU + 权重）

```bash
python examples/agentic.py --provider openai --model gpt-5 \
    --config configs/vision_full.json \
    --image examples/media/example_image.jpg \
    "Estimate the 3D volume of the potato"
```

> 注意：仓库已把主流程代码拍平到 `pipeline/`，`examples/` 未纳入本次整理；冒烟测试也可直接用
> `pipeline/run_pipeline_no_scaling_our_infer.sh` 跑单个数据集。

---

## 6. 运行

```bash
conda activate toolshed
cd ~/zzn/project/SpatialMem
set -a; source .env; set +a

# 推理（加载冻结的 train memory，注入 top-k 轨迹）
bash pipeline/run_pipeline_no_scaling_our_infer.sh

# 或单次运行
cd pipeline && python pipeline_memory.py \
    --data-root ../data/v3_test/INDOOR_OS \
    --output_dir ./result_infer_topk/demo \
    --hierarchy-memory-path ../result_train/gpt-5.4-nano_pipeline_no_scaling_INDOOR_OS_memories_reasoningbank/hierarchy.json \
    --freeze-memory \
    --config ../configs/vision_our.json \
    --agent-model gpt-5.4-nano-2026-03-17 \
    --memory-top-k 4
```

> `run_pipeline_no_scaling_our_infer.sh` 里默认 `CUDA_VISIBLE_DEVICES="4,5"`，按需修改。

---

## 7. 常见问题 / 已知冲突

| 问题 | 说明 / 处理 |
|------|-------------|
| `numpy` 冲突 | `tool_depth`（ml-depth-pro）需要 `numpy<2.0.0`，与基础的 `numpy>=2.0.0` 冲突 → **必须放独立环境**。 |
| `torch` 版本 | 不同工具用不同 CUDA 轮子（cu118 / cu121 / cu124），按各 requirements 文件里的 `--index-url` 装。 |
| Python / Ray 版本不一致 | 会直接导致 Ray 序列化失败 → 始终用 `create_tool_env.sh` 建环境以自动对齐版本。 |
| GroundingDINO / detectron2 编译 | 用 `--no-build-isolation` 安装；若失败，先 `pip install ninja`。 |
| editable 指向旧目录 | 若 `import toolshed` 指向 `SpaceTools-Toolshed/...`，在对应环境重新 `pip install -e .`。 |
| 首次启动很慢 | 视觉工具首次会下载 HuggingFace 权重（~30 GB），之后走缓存。 |
| `run.sh` 参数过时 | `pipeline/run.sh` 用的是旧参数（`--memory-dir`），请改用 `run_pipeline_no_scaling_*.sh`。 |
