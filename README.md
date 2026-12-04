# SpatialMem

Tool-augmented spatial reasoning with **hierarchical reasoning-bank memory**, built on top of
[SpaceTools](https://github.com/spacetools/SpaceTools).

This repository consolidates the code previously scattered across
`~/zzn/project/SpaceTools-Toolshed` into a self-contained project: the tool library, the research
pipeline, configs, install scripts, datasets, and pre-built memory banks.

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

## Repository layout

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

## Prerequisites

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

## Installation

> **Rule of thumb**: every environment must use the **same Python version** (3.10) and
> **Ray version** (2.47.1), and must be able to `import toolshed` (`pip install -e .`).

### 1. Base environment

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

### 2. Tool environments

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

### 3. Model checkpoints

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

### 4. Environment variables / API keys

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

### 5. Verify the installation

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

## Datasets

`data/` contains the datasets the pipeline reads. Only these are needed (git-ignored):

| Path | Purpose |
|------|---------|
| `data/v3_test/{INDOOR_OS,INDOOR_OO,INDOOR_OC,OUTDOOR_OS,OUTDOOR_OO,OUTDOOR_OC}/` | evaluation splits (`annotations.json`, `baseline_annotations.json`, `images/`) |
| `data/v3_train/` | train splits for memory induction |
| `data/qspatialplus_test/` | Q-Spatial+ annotations + images |

## Running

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

## Troubleshooting / known conflicts

| Issue | Notes / fix |
|-------|-------------|
| `numpy` conflict | `tool_depth` (ml-depth-pro) needs `numpy<2.0.0`, conflicting with the base `numpy>=2.0.0` → keep it in a separate env. |
| `torch` version | different tools use different CUDA wheels (cu118 / cu121 / cu124); follow each requirements file's `--index-url`. |
| Python / Ray version mismatch | causes Ray serialization failures → always create envs via `create_tool_env.sh` to align versions. |
| GroundingDINO / detectron2 build fails | install with `--no-build-isolation`; if it still fails, `pip install ninja` first. |
| editable points to old dir | if `import toolshed` points to `SpaceTools-Toolshed/...`, re-run `pip install -e .` in that env. |
| slow first launch | vision tools download HuggingFace weights (~30 GB) on first use, then cache. |
| outdated `run.sh` | `pipeline/run.sh` uses old flags (`--memory-dir`); use `run_pipeline_no_scaling_*.sh` instead. |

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
