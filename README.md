# farm-ops-docker-verifier

[![Dockerized Farm-Ops Oracle CI](https://github.com/aadupale-cpu/farm-ops-docker-verifier/actions/workflows/ci.yml/badge.svg)](https://github.com/aadupale-cpu/farm-ops-docker-verifier/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg)](Dockerfile)
[![Open QA Runner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aadupale-cpu/farm-ops-docker-verifier/blob/main/notebooks/farm_ops_qa_runner.ipynb)
[![Open 6-LLM Benchmark in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aadupale-cpu/farm-ops-docker-verifier/blob/main/notebooks/hf_6llm_farmops_benchmark.ipynb)

Containerized multi-farm bed and crew scheduling constraint solver (`scipy.optimize.milp` / HiGHS), independent `pytest` verification oracle, 6-LLM Hugging Face research benchmark, and kid-friendly interactive lab modeled on **Bến Tre, Mekong Delta** agricultural operations.

Built as a clean Dockerized verification proof-of-work repository for multi-agent evaluation and operations-research QA roles (**Turing Multi-Agent**, **Alignerr**, **Mindrift**).

## Architecture (Four Clean Layers)

1. **Pure-Code MILP Backend & Containerized Oracle (`src/scheduler.py`, `tests/test_oracle.py`, `Dockerfile`, `.github/workflows/ci.yml`):** Deterministic HiGHS constraint solver, 6 seeded multi-agent failure traps (`OPS-01`–`OPS-06`), containerized `pytest -v` verification oracle, and 100-point rubric (`EVALUATION_RUBRIC.md`).
2. **Backend & Kids Lab Colab Runner (`notebooks/farm_ops_qa_runner.ipynb`):** 1-click Colab sandbox running `src/scheduler.py`, `pytest -v`, JSON snapshot export (`docs/data/farmops_summary.json`), and an inline preview of the kids interactive lab.
3. **6-LLM Hugging Face Research Benchmark (`scripts/eval_hf_llms.py`, `notebooks/hf_6llm_farmops_benchmark.ipynb`, `results/`):** GPU-ready Colab notebook evaluating **Inkling**, **Qwen**, **Gemma**, **DeepSeek-R1-Distill**, **Llama 3.1**, and **Phi-4-mini** against all 6 operational traps, with an offline `--mode simulate` dry-run flag (`is_simulated=True`).
4. **Educational Frontend (`docs/index.html`, `docs/data/farmops_summary.json`):** Mobile-first AMOLED black (`#000000`) interactive playground translating harvest scheduling, coastal salinity tolerance, and metric unit normalization into kid-friendly games (live via GitHub Pages at `https://aadupale-cpu.github.io/farm-ops-docker-verifier/`).

## Quickstart (Docker — Recommended)

```bash
docker build -t farm-ops-docker-verifier .
docker run --rm farm-ops-docker-verifier
docker run --rm farm-ops-docker-verifier python -m src.scheduler
```

## Quickstart (Local Python)

```bash
pip install -r requirements.txt
pytest -v
python -m src.scheduler --export-json docs/data/farmops_summary.json
python scripts/eval_hf_llms.py --mode simulate
```

## 6-LLM Hugging Face Research Benchmark

External researchers can run live GPU inference across 6 open-weight models directly in [`notebooks/hf_6llm_farmops_benchmark.ipynb`](notebooks/hf_6llm_farmops_benchmark.ipynb) (Colab L4/A100 recommended, 4-bit NF4 quantization enabled by default):

| Model | Hugging Face ID | Family | Params | License |
| --- | --- | --- | --- | --- |
| Inkling-2-Mini | `thinkingmachines/Inkling-2-Mini` | Inkling | 26.4B / 3.4B active | Apache-2.0 |
| Qwen3-4B-Instruct | `Qwen/Qwen3-4B-Instruct-2507` | Qwen | 4.0B | Apache-2.0 |
| Gemma-4-E2B-it | `google/gemma-4-E2B-it` | Gemma | 2.3B eff. | Gemma Terms |
| DeepSeek-R1-Distill-Qwen-7B | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | DeepSeek | 7.6B | MIT |
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | Llama | 8.0B | Llama 3.1 Community (gated) |
| Phi-4-mini-instruct | `microsoft/Phi-4-mini-instruct` | Phi | 3.8B | MIT |

> **Dry-Run vs. Live Inference:** `results/llm_benchmark_scores_simulated.csv` is generated via `--mode simulate` (`is_simulated=True`) strictly to verify the deterministic rubric grader, hard fail-gates, and CSV/JSON schema without downloading model weights locally. Run `notebooks/hf_6llm_farmops_benchmark.ipynb` with `RUN_MODE = "live"` on GPU to produce real model scores (`results/llm_benchmark_scores_live.csv`).

## Six Seeded Multi-Agent Failure Traps Verified by `test_oracle.py`

| Trap ID | Hard Constraint | Common LLM Agent Mistake | Deterministic Oracle Guard |
| --- | --- | --- | --- |
| `OPS-01` | Crew Daily Capacity | Assigning `12.0 h` to a crew capped at `8.0 h/day` | Flags `CREW_DAILY_CAPACITY_EXCEEDED` |
| `OPS-02` | Harvest Windows | Scheduling harvest outside `[min_harvest_day, max_harvest_day]` | Flags `HARVEST_WINDOW_VIOLATED` |
| `OPS-03` | Metric Unit Normalization | Summing mixed `m2`/`ha`, `minutes`/`hours`, `kg`/`tonnes` (`5,861.7` yield) | Audits 7 conversions -> `2.80 ha`, `17.55 tonnes`, `8.0 h` |
| `OPS-04` | Coastal Salinity Tolerance | Assigning salt-sensitive Pomelo (`max 1.5 dS/m`) to Ba Tri `3.8 dS/m` bed | Flags `SALINITY_TOLERANCE_EXCEEDED` |
| `OPS-05` | Bed Exclusivity | Assigning two harvest tasks to `BED_01` on the same day | Flags `BED_DOUBLE_BOOKED` |
| `OPS-06` | Infeasibility Detection | Hallucinating a partial/broken schedule when labor capacity is too low | Returns structured `INFEASIBLE` (`CAPACITY_OR_WINDOW_BOTTLENECK`) |

## Verified Outputs

### 1. MILP Solver (`python -m src.scheduler --export-json docs/data/farmops_summary.json`)

```text
=== BEN TRE MULTI-FARM MILP SCHEDULER REPORT ===
Status: OPTIMAL | Objective: 4.95
Area: 2.8 ha | Yield: 17.55 tonnes | Labor: 26.0 h / 23.5 h daily fleet cap
Unit Conversions Audited: 7 | Home-Farm Matches: 6/6

  Day 1 | TASK_01 (Green Pomelo (Bưởi da xanh)) -> BED_01 [FARM_CT] | CREW_A (HOME, 5.0 h)
  Day 1 | TASK_02 (Water Spinach (Rau muống)) -> BED_02 [FARM_CT] | CREW_A (HOME, 3.0 h)
  Day 1 | TASK_06 (Dwarf Coconut (Dừa xiêm lùn)) -> BED_06 [FARM_BT] | CREW_C (HOME, 4.0 h)
  Day 2 | TASK_03 (Chili Pepper (Ớt hiểm)) -> BED_03 [FARM_GT] | CREW_B (HOME, 4.5 h)
  Day 3 | TASK_04 (Dragon Fruit (Thanh long)) -> BED_04 [FARM_GT] | CREW_B (HOME, 4.0 h)
  Day 3 | TASK_05 (OM18 Salt-Tolerant Rice) -> BED_05 [FARM_BT] | CREW_C (HOME, 5.5 h)
```

### 2. Pytest Verification Oracle (`pytest -v`)

```text
tests/test_oracle.py::test_solver_produces_optimal_zero_violation_schedule PASSED [ 12%]
tests/test_oracle.py::test_ops_01_oracle_catches_crew_capacity_overflow PASSED [ 25%]
tests/test_oracle.py::test_ops_02_oracle_catches_harvest_window_violation PASSED [ 37%]
tests/test_oracle.py::test_ops_03_metric_unit_normalization_and_audit_trail PASSED [ 50%]
tests/test_oracle.py::test_ops_04_oracle_catches_salinity_mismatch PASSED [ 62%]
tests/test_oracle.py::test_ops_05_oracle_catches_bed_double_booking PASSED [ 75%]
tests/test_oracle.py::test_ops_06_solver_flags_infeasible_capacity_cleanly PASSED [ 87%]
tests/test_oracle.py::test_hf_6llm_benchmark_simulate_and_fail_gates PASSED [100%]
========================= 8 passed in 0.64s =========================
```

## Key Documentation
- [`EVALUATION_RUBRIC.md`](EVALUATION_RUBRIC.md) — 100-point Multi-Agent Operations Verification Rubric, automatic fail-gates, and calibration anchors.
- [`DATA_SOURCES.md`](DATA_SOURCES.md) — Metric schema, Bến Tre district model, verified JSON/CSV outputs, and canonical ground-truth totals.
