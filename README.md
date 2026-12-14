# SpatialMem

**SpatialMem: Building Quantitative Spatial Reasoning Agents with Hierarchical Memory** — accepted at **EACL 2027**.

Tool-augmented spatial reasoning with **hierarchical reasoning-bank memory**, built on top of
[SpaceTools](https://github.com/spacetools/SpaceTools).

The pipeline runs a tool-using LLM agent, records evaluation signals, induces a hierarchical
`Scene → QuestionType → Object → entries` memory bank, and injects the best confirmed
trajectories at inference time.

[![🤗 Datasets](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-MetricBench-yellow)](https://huggingface.co/datasets/compasszzn/MetricBench)

> **📦 Datasets — [compasszzn/MetricBench](https://huggingface.co/datasets/compasszzn/MetricBench)**
> Annotation + image archives live there: `v3_train.zip`, `v3_test.zip` (the v3 splits) and
> `other_test.zip` (the remaining benchmarks). See [Datasets](#datasets) for download commands and
> the expected layout.

## Repository layout

```
SpatialMem/
├── toolshed/                 # tool-server library (pip install -e .)
├── configs/                  # tool-server configs (vision_our.json is the main setting)
├── install_tools/            # conda env setup scripts + per-tool requirements
├── pipeline/                 # research pipeline (agent + memory)
│   ├── pipeline_memory.py             # single-agent entry point (evolving + frozen memory)
│   ├── agentic_qspatialplus_memory.py # agent loop, eval signals, memory retrieval/injection
│   ├── memory_hierarchy.py            # hierarchical memory bank IO
│   ├── induce_memory.py               # memory induction (criteria: gt / autoeval / llm_judge)
│   ├── induce_scaling.py  pipeline_scaling.py
│   ├── evaluate/  prompts/  utils/  static/
│   └── run_*.sh                       # batch driver scripts per dataset / mode
├── third_party/              # vendored tool sources (grounding dino, unidepth, wilddet3d, ...)
├── data/                     # v3_test/ (INDOOR,OUTDOOR), other_test/, v3_train/, qspatialplus_test/
└── result_train/             # pretrained hierarchy memories (6 × hierarchy.json)
```

Shipped here: `toolshed/`, `configs/`, `install_tools/`, `pipeline/`, and the six memory banks
`result_train/*_memories_reasoningbank/hierarchy.json` (~770 KB).

Not shipped: `third_party/` (vendored tool sources), `data/` (datasets), and anything produced by
a run. See [Configuration](#configuration-paths--credentials-to-change) and [Datasets](#datasets)
for how to provide them.

## Prerequisites

| Requirement | Details |
|-------------|---------|
| OS | Linux (tested on Ubuntu 20.04/22.04) |
| Python | **3.10** |
| Conda | Miniconda / Anaconda |
| CUDA | 11.8+ (GPU tools) |
| GPU | ≥40 GB VRAM per card recommended; `configs/vision_our.json` splits per-tool GPU fractions across devices |
| Disk | ~30 GB for model weights, plus datasets |

Every conda environment must share the **same Python (3.10)** and **Ray (2.47.1)** version.

---

## Configuration (paths & credentials to change)

This repository ships **placeholder paths** — set them to your own environment before running.

**Path conventions.** All commands below use two shell variables:

| Variable | Meaning |
|----------|---------|
| `$SM` | absolute path to your local checkout of this repository |
| `$WEIGHTS` | absolute directory holding the model weights |

Set them once per shell before running anything:

```bash
export SM=/path/to/SpatialMem     # your checkout
export WEIGHTS=/path/to/models    # your weights root
```

`/path/to/SpatialMem` and `/path/to/models` are the literal placeholders in
`configs/vision_our*.json`; keep `$WEIGHTS` equal to whatever you replace `/path/to/models` with.

1. **Model weights** — in every `configs/vision_our*.json`, replace:
   - `/path/to/models/...` → your model root (Qwen3-VL, Molmo, bert-base-uncased, sam3, moge, unidepth, depth_pro, wilddet3d, lingbot-depth)
   - `/path/to/SpatialMem/third_party/GroundingDINO/...` → your checkout's `third_party/GroundingDINO/...`

   Bulk edit from the repo root:
   ```bash
   cd "$SM"
   sed -i "s#/path/to/SpatialMem#$SM#g; s#/path/to/models#$WEIGHTS#g" configs/vision_our*.json
   ```

2. **Relative data / memory paths** (no change needed if you keep the layout; the run scripts `cd` into `pipeline/` first):
   - datasets: `../data/v3_test/` (INDOOR/OUTDOOR), `../data/other_test/` (everything else),
     `../data/v3_train/`, `../data/qspatialplus_test/`
   - trained memory: `../result_train/*_memories_reasoningbank/` (shipped with the repo)
   - configs: `../configs/vision_our.json`

3. **Credentials / LLM endpoint** — `cp .env.example .env` and set:
   - `OPENAI_API_KEY` (required — run scripts fail fast if unset)
   - `OPENAI_BASE_URL` (scripts use `${OPENAI_BASE_URL:-https://api.openai.com/v1}`)

   The Python providers default to `https://api.openai.com/v1` and read `OPENAI_BASE_URL` from the environment.

4. **Vendored tool sources** live under `third_party/` (not committed). Download/place them per the per-tool sections below.

---

## Installation

### 1. Base environment

```bash
conda create -n toolshed python==3.10 -y
conda activate toolshed

cd "$SM"
pip install -e .
```

This installs `ray[default]==2.47.1`, `numpy>=2.0.0`, `openai`, `fastapi`, `uvicorn`, etc., and
`toolshed` itself in editable mode.

Verify:

```bash
python -c "import ray, toolshed; print(ray.__version__, toolshed.__file__)"
```

### 2. Tool environments

Each vision tool lives in its **own** conda environment (their `torch` / `numpy` requirements
conflict). `configs/vision_our.json` selects an environment per tool via the `"conda_env"` field.

Two helper scripts are provided:

- `install_tools/create_tool_env.sh <env>` — creates a blank env with matching Python + Ray and
  activates it. **Must be sourced** from the base env: `source install_tools/create_tool_env.sh ...`
- `install_tools/setup_tool_env.sh <env> <tool>` — does the above, then `pip install -e .`, then
  runs the matching `install_tools/tool_scripts/install_<tool>.sh`.

The per-tool sections below give the exact commands. After creating an env, always
`pip install -e .` inside it so the tool can `import toolshed`.

> Below, `$SM` and `$WEIGHTS` are the variables defined in
> [Configuration](#configuration-paths--credentials-to-change).

### 3. Per-tool installation

#### qwenvl — Qwen3-VL (`tool_qwenvl`)

```bash
conda activate toolshed
source install_tools/create_tool_env.sh tool_qwenvl
pip install -e .
pip install -r install_tools/requirements/tool-qwenvl.txt
```

Weights: **Qwen3-VL-8B-Instruct** — https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir "$WEIGHTS/Qwen3-VL-8B-Instruct"
```

#### molmo / vision_ops / metric_ops (`tool_vlm`)

One environment serves three tools.

```bash
conda activate toolshed
source install_tools/setup_tool_env.sh tool_vlm vlm
# manual equivalent:
#   source install_tools/create_tool_env.sh tool_vlm && pip install -e .
#   pip install -r install_tools/requirements/tool-vlm.txt
```

Weights (only Molmo needs them): **Molmo-7B-D-0924** — https://huggingface.co/allenai/Molmo-7B-D-0924
```bash
huggingface-cli download allenai/Molmo-7B-D-0924 --local-dir "$WEIGHTS/Molmo-7B-D-0924"
```
`vision_ops` and `metric_ops` are code-only (no weights).

#### grounding_dino — GroundingDINO (`tool_grounding_dino`)

```bash
conda activate toolshed
source install_tools/create_tool_env.sh tool_grounding_dino
pip install -e .
pip install -r install_tools/requirements/tool-grounding_dino.txt
# the groundingdino Python package (commented out in the requirements file):
pip install git+https://github.com/IDEA-Research/GroundingDINO.git --no-build-isolation
```

Weights: **GroundingDINO SwinT** — https://huggingface.co/ShilongLiu/GroundingDINO
```bash
huggingface-cli download ShilongLiu/GroundingDINO groundingdino_swint_ogc.pth \
    --local-dir "$SM/third_party/GroundingDINO/weights"
```
Text encoder: **bert-base-uncased** — https://huggingface.co/google-bert/bert-base-uncased
```bash
huggingface-cli download google-bert/bert-base-uncased --local-dir "$WEIGHTS/bert-base-uncased"
```
The config/weights paths already point into `third_party/GroundingDINO/`.

#### sam2 — SAM2 (`tool_sam2`)

```bash
conda activate toolshed
source install_tools/setup_tool_env.sh tool_sam2 sam2
```

Weights: downloaded automatically from HuggingFace on first use —
**facebook/sam2.1-hiera-small** — https://huggingface.co/facebook/sam2.1-hiera-small

#### sam3 — SAM3 (`tool_sam3`)

```bash
conda activate toolshed
source install_tools/create_tool_env.sh tool_sam3
pip install -e .
pip install -r install_tools/requirements/tool-sam3.txt
```

Weights: **SAM3** — https://huggingface.co/facebook/sam3
```bash
huggingface-cli download facebook/sam3 sam3.pt --local-dir "$WEIGHTS/sam3"
```

#### moge — MoGe-2 depth (`tool_moge`)

```bash
conda activate toolshed
source install_tools/create_tool_env.sh tool_moge
pip install -e .
pip install git+https://github.com/microsoft/MoGe.git
```

Weights: **MoGe-2 ViT-L (normal)** — https://huggingface.co/Ruicheng/moge-2-vitl-normal
```bash
huggingface-cli download Ruicheng/moge-2-vitl-normal --local-dir "$WEIGHTS/moge-2-vitl-normal"
```

#### unidepth — UniDepth v2 (`tool_unidepth`)

```bash
conda activate toolshed
source install_tools/create_tool_env.sh tool_unidepth
pip install -e .
pip install -r install_tools/requirements/tool-unidepth.txt
```

Weights: **UniDepth v2 ViT-L** — https://huggingface.co/lpiccinelli/unidepth-v2-vitl14
```bash
huggingface-cli download lpiccinelli/unidepth-v2-vitl14 --local-dir "$WEIGHTS/unidepth"
```

#### depth_pro — DepthPro (`tool_depth`)

```bash
conda activate toolshed
source install_tools/setup_tool_env.sh tool_depth depth
# this also prompts for a checkpoint dir and downloads depth_pro.pt
```

Weights: **Apple DepthPro** — https://huggingface.co/apple/DepthPro
```bash
huggingface-cli download apple/DepthPro depth_pro.pt --local-dir "$WEIGHTS"
```

#### pointcloud_to_bbox — 3D bounding box (`tool_bbox`)

```bash
conda activate toolshed
source install_tools/setup_tool_env.sh tool_bbox bbox
```
Code-only (uses `open3d` / `opencv`), no weights.

#### ovmono3d — OVMono3D (`tool_ovmono3d`)

The tool imports the vendored package `third_party/ovmono3d/cubercnn` and reads the default
config/weights under `third_party/ovmono3d/`.

```bash
conda activate toolshed
source install_tools/create_tool_env.sh tool_ovmono3d
pip install -e .
pip install numpy\>=2.0.0
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu118
pip install git+https://github.com/IDEA-Research/GroundingDINO.git --no-build-isolation
pip install git+https://github.com/yaojin17/detectron2.git --no-build-isolation
```

Weights: **OVMono3D-LIFT** (`checkpoints/ovmono3d_lift.pth`) — https://github.com/uva-cv-lab/OVMono3D
```bash
# the repo's setup.sh downloads the checkpoint into third_party/ovmono3d/checkpoints
cd third_party/ovmono3d && sh setup.sh && cd -
```

#### wilddet3d — WildDet3D (`tool_wilddet3d`)

The tool imports the vendored package `third_party/WildDet3D/wilddet3d`.

```bash
conda activate toolshed
source install_tools/create_tool_env.sh tool_wilddet3d
pip install -e .
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install vis4d==1.0.0
pip install git+https://github.com/SysCV/vis4d_cuda_ops.git --no-build-isolation --no-cache-dir
# WildDet3D's own requirements.txt:
pip install -r third_party/WildDet3D/requirements.txt
```

Weights: **WildDet3D** — https://huggingface.co/allenai/WildDet3D
```bash
huggingface-cli download allenai/WildDet3D wilddet3d_alldata_all_prompt_v1.0.pt --local-dir "$WEIGHTS/wilddet3d"
```
Depth backend: **LingBot-Depth** — https://huggingface.co/robbyant/lingbot-depth-postrain-dc-vitl14
```bash
huggingface-cli download robbyant/lingbot-depth-postrain-dc-vitl14 --local-dir "$WEIGHTS/lingbot-depth-postrain-dc-vitl14"
```

#### code_executor — Python code tool (`toolshed`)

Runs in the base environment; nothing extra to install.

### 4. Model weight reference

| Tool | Weight | Source link |
|------|--------|-------------|
| qwenvl | Qwen3-VL-8B-Instruct | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| molmo | Molmo-7B-D-0924 | https://huggingface.co/allenai/Molmo-7B-D-0924 |
| grounding_dino | groundingdino_swint_ogc.pth | https://huggingface.co/ShilongLiu/GroundingDINO |
| grounding_dino | bert-base-uncased | https://huggingface.co/google-bert/bert-base-uncased |
| sam2 | sam2.1-hiera-small (auto) | https://huggingface.co/facebook/sam2.1-hiera-small |
| sam3 | sam3.pt | https://huggingface.co/facebook/sam3 |
| moge | moge-2-vitl-normal | https://huggingface.co/Ruicheng/moge-2-vitl-normal |
| unidepth | unidepth-v2-vitl14 | https://huggingface.co/lpiccinelli/unidepth-v2-vitl14 |
| depth_pro | depth_pro.pt | https://huggingface.co/apple/DepthPro |
| ovmono3d | ovmono3d_lift.pth | https://github.com/uva-cv-lab/OVMono3D |
| wilddet3d | wilddet3d_alldata_all_prompt_v1.0.pt | https://huggingface.co/allenai/WildDet3D |
| wilddet3d | lingbot-depth-postrain-dc-vitl14 | https://huggingface.co/robbyant/lingbot-depth-postrain-dc-vitl14 |
| pointcloud_to_bbox / code_executor | — | no weights |

Point the absolute paths in `configs/vision_our*.json` at your local weight locations. Check them:

```bash
python - <<'PY'
import json, os
cfg = json.load(open("configs/vision_our.json"))
for tool, tc in cfg.items():
    for k, v in tc.get("args", {}).items():
        if isinstance(v, str) and v.startswith("/"):
            print(("OK  " if os.path.exists(v) else "MISS"), tool, k, v)
PY
```

### 5. Environment variables / LLM provider

```bash
cd "$SM"
cp .env.example .env
set -a; source .env; set +a
```

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | main LLM gateway used by the agent |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` | Anthropic gateway |
| `ZHIPUAI_API_KEY` / `DEEPSEEK_API_KEY` | other models (induce/eval) |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | embedding for memory retrieval |

`.env` is git-ignored. The run scripts pass `--base-url` explicitly; make sure it is reachable.
Note that the bundled OpenAI provider adds `reasoning_effort` for `gpt-5*` models, which some
gateways reject together with function tools — in that case use a non-`gpt-5*` model for the agent.

### 6. Verify

```bash
conda activate toolshed
cd "$SM/pipeline"

python -c "import memory_hierarchy, prompts.memory_instruction, utils.clients"
python -c "import agentic_qspatialplus_memory, pipeline_memory"
python pipeline_memory.py --help
```

Minimal tool check (no vision models):

```python
from toolshed import start_toolkit, get_toolkit
handle = start_toolkit({"calculator": {"resources": {"num_cpus": 1, "num_gpus": 0}}})
print(get_toolkit().calculator.add(4, 5).value)   # -> 9
```

---

## Running

Batch driver scripts in `pipeline/`:

| Script | Data | Mode |
|--------|------|------|
| `run_pipeline_no_scaling_our_train.sh` | `v3_train` | build / evolve the hierarchy memory (train) |
| `run_pipeline_no_scaling_our_infer.sh` | `v3_test` (INDOOR/OUTDOOR) | inference — load a frozen memory, inject top-k confirmed trajectories |
| `run_pipeline_no_scaling_our_infer_no_memory.sh` | `v3_test` | ablation without memory |
| `run_pipeline_no_scaling_our_train_online.sh` | `other_test` (Q-Spatial/ScanNet) | online evolve on test questions |
| `run_pipeline_no_scaling_our_infer_other.sh` | `other_test/blink_depth` | cross-benchmark inference (BLINK) |
| `run_pipeline_no_scaling_our_infer_other_no_memory.sh` | `other_test` (Q-Spatial/ScanNet) | cross-benchmark, without memory |
| `run_pipeline_no_scaling_our_train_online_srgpt.sh` | `other_test` (SpatialRGPT) | online evolve (SpatialRGPT) |
| `run_pipeline_no_scaling_our_infer_case_study.sh` | `v3_test` | qualitative case-study dumps |

`data/v3_test/` holds the six v3 splits (`INDOOR_*`, `OUTDOOR_*`); every other benchmark (BLINK,
CV-Bench, MMSI, Q-Spatial, SpatialRGPT) lives under `data/other_test/`. Each script resolves the
base from the split name, so a commented-out `INDOOR_*`/`OUTDOOR_*` entry still resolves correctly.

All scripts `cd` into `pipeline/`, read `../data/` and `../configs/`, and write results under
`pipeline/result_infer*/`. Example:

```bash
conda activate toolshed
cd "$SM"
set -a; source .env; set +a
bash pipeline/run_pipeline_no_scaling_our_infer.sh
```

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
    --agent-model gpt-4o \
    --criteria gt \
    --memory_mode reasoningbank \
    --memory-top-k 4
```

`pipeline_memory.py` spawns **one** agent process (vision/tool models load once) and, when
evolving, runs `induce_memory` in-place; with `--no-pipeline-evolve` it runs
`evaluate_qspatial_trajectory.py` per item instead (ablation).

## Datasets

All annotation + image archives live in one Hugging Face dataset repo:
**https://huggingface.co/datasets/compasszzn/MetricBench**

`v3_train.zip` and `v3_test.zip` carry the v3 train / test splits; `other_test.zip` carries the
remaining benchmarks (Q-Spatial, Q-Spatial/ScanNet, BLINK, CV-Bench, MMSI). Download and unpack
them all into `data/`:

```bash
cd "$SM" && mkdir -p data && cd data
for z in v3_train v3_test other_test; do
    curl -L -O "https://huggingface.co/datasets/compasszzn/MetricBench/resolve/main/$z.zip"
    unzip -q "$z.zip"     # extracts as v3_train/, v3_test/ and other_test/
done
```

Each archive unpacks straight into the paths the pipeline expects and stays git-ignored:

| Archive | Splits | Size |
|---------|--------|------|
| `v3_train.zip` | `INDOOR_{OS,OO,OC}`, `OUTDOOR_{OS,OO,OC}` | 175 MB |
| `v3_test.zip` | `INDOOR_{OS,OO,OC}`, `OUTDOOR_{OS,OO,OC}` | 175 MB |
| `other_test.zip` | `Qspatialplus_OO`, `Qspatial_scannet_{OO,OS}`, `blink_depth`, `cvbench_{depth,distance,relation}`, `mmsi` | 434 MB |

Every archive is self-contained: each annotation's `image_filename` resolves inside the extracted
tree, so no extra download is needed for these splits.

The SpatialRGPT-Bench splits (`srgpt_distance_data`, `srgpt_height_data`, `srgpt_width_data`,
`srgpt_horizontal_distance_data`, `srgpt_vertical_distance_data`) are **annotations only** in this
repository. Their images come from the SpatialRGPT-Bench release and must be placed at
`data/other_test/<split>/images/`.

Q-Spatial+ (`data/qspatialplus_test/`) is used by the online Q-Spatial runs and is not part of the
three archives above.

The six shipped memories were induced with `gpt-5.4-nano` on `data/v3_train/` by
`pipeline/run_pipeline_no_scaling_our_train.sh`, one bank per split. Inference on a split needs the
matching `data/v3_test/<SPLIT>/` directory; re-running the train script rebuilds the bank.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `numpy` conflict | `tool_depth` (ml-depth-pro) needs `numpy<2.0.0`; keep it in its own env. |
| `torch` version | follow each requirements file's `--index-url` (cu118 / cu121 / cu124). |
| Python / Ray mismatch | always create envs via `create_tool_env.sh` to align versions. |
| GroundingDINO / detectron2 build fails | install with `--no-build-isolation`; `pip install ninja` first. |
| `import toolshed` points to the wrong path | re-run `pip install -e .` inside that env. |
| `ModuleNotFoundError` for a tool package at startup | the tool imports its package lazily in `__init__`; install the package listed in its section above. |
| slow first launch | vision tools download HuggingFace weights on first use (~30 GB). |

## Citation

**SpatialMem: Building Quantitative Spatial Reasoning Agents with Hierarchical Memory** — accepted at EACL 2027.

This work is built on SpaceTools. If you use the underlying tool-augmented framework, please cite:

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
