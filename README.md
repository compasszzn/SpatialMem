# SpatialMem

Tool-augmented spatial reasoning with **hierarchical reasoning-bank memory**, built on top of
[SpaceTools / Toolshed](https://github.com/NVlabs/SpaceTools-Toolshed).

This repository consolidates the code that was previously scattered across
`~/zzn/project/SpaceTools-Toolshed`:

- **`toolshed/`** — the distruted Ray-based tool-server library (pip-installable package).
- **`pipeline/`** — the research pipeline that runs the tool agent, records evaluation
  signals, induces a hierarchical `Scene → QuestionType → Object → entries` memory bank, and
  re-injects the best confirmed trajectories at inference time.
- **`configs/`** — tool-server JSON configs (`vision_our*.json`, etc.).
- **`install_tools/`** — per-tool conda environment setup scripts.
- **`third_party/`** — vendored tool source repos (`GroundingDINO`, `UniDepth`, `WildDet3D`,
  `ovmono3d`, `Bunny`, `apex`).
- **`data/`** — the datasets the pipeline reads (`v3_test`, `v3_train`, `qspatialplus_test`).
- **`result_train/`** — pre-built trained memory banks (`*_memories_reasoningbank/hierarchy.json`).

> Model weights are **not** vendored; they are referenced by absolute path from
> `/hpc2hdd/home/mpeng885/zzn_data/...` (see `configs/vision_our*.json`).

## Repository layout

```
SpatialMem/
├── toolshed/                 # Ray-based tool-server library  (pip install -e .)
├── configs/                  # tool-server configs
├── install_tools/            # conda env setup scripts
├── pipeline/                 # research pipeline (agentic + memory)
│   ├── pipeline_memory.py            # single-agent entry point (evolving + frozen memory)
│   ├── agentic_qspatialplus_memory.py# agent loop, eval signals, memory retrieval/injection
│   ├── memory_hierarchy.py           # hierarchical memory bank IO
│   ├── induce_memory.py              # memory induction (criteria: gt / autoeval / llm_judge)
│   ├── induce_scaling.py  pipeline_scaling.py
│   ├── evaluate/  prompts/  utils/  static/
│   └── run_*.sh                      # batch driver scripts per dataset / mode
├── third_party/              # GroundingDINO, UniDepth, WildDet3D, ovmono3d, Bunny, apex
├── data/                     # v3_test/, v3_train/, qspatialplus_test/
└── result_train/             # trained hierarchy memories
```

## Prerequisites

| Requirement | Details |
|-------------|---------|
| **OS** | Linux |
| **Python** | 3.10 |
| **Conda** | Miniconda / Anaconda |
| **CUDA** | 11.8+ (GPU tools) |
| **GPU** | NVIDIA GPUs; the `vision_our.json` config splits per-tool GPU fractions across multiple devices |

## Environment & Installation

> 📘 **完整的逐步安装说明见 [INSTALL.md](INSTALL.md)**（含每个工具环境的依赖、checkpoint 路径、常见冲突排查）。
> 下面只给最简快速版本。

### 1. Base environment

```bash
conda create -n toolshed python==3.10 -y
conda activate toolshed
cd SpatialMem
pip install -e .
```

`toolshed` requires Python and Ray versions to match exactly across all tool environments.

### 2. Tool environments

Each vision tool lives in its own conda env (conflicting dependencies). The
`install_tools/setup_tool_env.sh` helper creates matching envs. For example:

```bash
conda activate toolshed

source install_tools/setup_tool_env.sh tool_vlm vlm
source install_tools/setup_tool_env.sh tool_sam2 sam2
source install_tools/setup_tool_env.sh tool_depth depth
source install_tools/setup_tool_env.sh tool_bbox bbox
# ... see install_tools/setup_tool_env.sh and install_tools/requirements/ for the rest
```

The following envs are referenced by `configs/vision_our.json`:

```bash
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
# numpy>=2.0.0
# pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu118
# pip install git+https://github.com/IDEA-Research/GroundingDINO.git --no-build-isolation
# pip install git+https://github.com/yaojin17/detectron2.git --no-build-isolation
```

### 3. API keys

```bash
cp .env.example .env
# edit .env with your gateway keys
set -a; source .env; set +a
```

`.env` is git-ignored; never commit real keys.

## Datasets

`data/` contains the datasets used by the pipeline. Only these are needed:

| Path | Purpose |
|------|---------|
| `data/v3_test/{INDOOR_OS,INDOOR_OO,INDOOR_OC,OUTDOOR_OS,OUTDOOR_OO,OUTDOOR_OC}/` | evaluation splits (`annotations.json`, `baseline_annotations.json`, `images/`) |
| `data/v3_train/` | train splits for memory induction |
| `data/qspatialplus_test/` | Q-Spatial+ annotations + images |

Datasets are git-ignored (large). Keep them in place under `data/`.

## Running the memory pipeline

Scan the batch driver scripts in `pipeline/`:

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
bash pipeline/run_pipeline_no_scaling_our_infer.sh
```

### Single run (Python)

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

`pipeline_memory.py` spawns **one** agent process (so vision/tool models load once) and, when
evolving, runs `induce_memory` in-place; with `--no-pipeline-evolve` it runs
`evaluate_qspatial_trajectory.py` per item instead (ablation).

## Toolshed quick reference

Start a toolkit and use tools directly:

```python
from toolshed import start_toolkit, get_toolkit

tool_configs = {"calculator": {"resources": {"num_cpus": 1, "num_gpus": 0}}}
handle = start_toolkit(tool_configs)
toolkit = get_toolkit()
print(toolkit.calculator.add(4, 5).value)
```

Agentic workflow:

```python
from toolshed.agent import create_tool_agent
agent = create_tool_agent(toolkit, provider="openai", model="gpt-4o")
session = agent.create_session("s")
session.add_user_message("Compute 5! and reverse it", images=[])
print(agent.get_response("s")["response"])
```

CLI entry points: `toolshed-launch --config configs/vision_our.json`,
`toolshed-export-schemas -o tools.yaml`.

## Citation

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
