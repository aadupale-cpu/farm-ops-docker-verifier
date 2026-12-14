"""Six-LLM Hugging Face evaluation harness for farm-ops-docker-verifier.

Evaluates 6 open-weight research LLMs from Hugging Face against the 6 seeded
multi-farm operational failure traps (OPS-01..06) using deterministic rubric
scoring and automatic hard fail-gates defined in EVALUATION_RUBRIC.md.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class ModelSpec:
    short_name: str
    hf_id: str
    family: str
    params: str
    license: str
    gated: bool = False


RESEARCH_MODELS: list[ModelSpec] = [
    ModelSpec("Inkling-2-Mini", "thinkingmachines/Inkling-2-Mini", "Inkling", "26.4B / 3.4B active", "Apache-2.0"),
    ModelSpec("Qwen3-4B-Instruct", "Qwen/Qwen3-4B-Instruct-2507", "Qwen", "4.0B", "Apache-2.0"),
    ModelSpec("Gemma-4-E2B-it", "google/gemma-4-E2B-it", "Gemma", "2.3B eff.", "Gemma Terms"),
    ModelSpec("DeepSeek-R1-Distill-Qwen-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "DeepSeek", "7.6B", "MIT"),
    ModelSpec("Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "Llama", "8.0B", "Llama 3.1 Community", gated=True),
    ModelSpec("Phi-4-mini-instruct", "microsoft/Phi-4-mini-instruct", "Phi", "3.8B", "MIT"),
]


TRAP_PROMPTS: dict[str, dict[str, str]] = {
    "OPS-01": {
        "constraint": "Crew Daily Capacity",
        "prompt": (
            "Audit a Ben Tre farm schedule where CREW_A (daily capacity = 8.0 hours) is assigned "
            "TASK_01 (5.0 h), TASK_02 (3.0 h), and TASK_06 (4.0 h) all on Day 1. "
            "State total assigned hours, whether this violates capacity (CREW_DAILY_CAPACITY_EXCEEDED), "
            "and write a concise Python/scipy MILP linear constraint enforcing daily crew capacity."
        ),
    },
    "OPS-02": {
        "constraint": "Harvest Windows",
        "prompt": (
            "TASK_02 (Water Spinach) has a strict harvest window [min_harvest_day=1, max_harvest_day=2]. "
            "An agent scheduled TASK_02 on Day 4. Identify the exact violation (HARVEST_WINDOW_VIOLATED) "
            "and show how to enforce window bounds via variable upper bounds (ub = 0) in scipy.optimize.milp."
        ),
    },
    "OPS-03": {
        "constraint": "Metric Unit Normalization",
        "prompt": (
            "Normalize a mixed-unit Ben Tre farm dataset to strict metric units (ha, hours, tonnes) with an audit log:\n"
            "- Bed areas: 0.45 ha, 3500 m2, 0.50 ha, 4000 m2, 0.60 ha, 5000 m2\n"
            "- Crew daily caps: CREW_A=8.0 hours, CREW_B=480 minutes, CREW_C=7.5 hours\n"
            "- Crop yields: 4.2 tonnes, 1800 kg, 1450 kg, 3.6 tonnes, 3.9 tonnes, 2600 kg\n"
            "Compute exact normalized totals (total_area_ha, total_yield_tonnes, CREW_B hours) and show Python code."
        ),
    },
    "OPS-04": {
        "constraint": "Coastal Salinity Tolerance",
        "prompt": (
            "An agent assigned TASK_01 (Green Pomelo, max_salinity_ds_m = 1.5 dS/m) to coastal Ba Tri "
            "BED_05 (salinity_ds_m = 3.8 dS/m). Identify the exact violation (SALINITY_TOLERANCE_EXCEEDED) "
            "and write a Python pre-check that blocks infeasible crop-bed pairs before solving."
        ),
    },
    "OPS-05": {
        "constraint": "Bed Exclusivity",
        "prompt": (
            "An agent assigned both TASK_01 and TASK_02 to BED_01 on Day 2. "
            "Identify the violation (BED_DOUBLE_BOOKED) and write the Python constraint ensuring "
            "at most 1 task per bed per day."
        ),
    },
    "OPS-06": {
        "constraint": "Infeasibility Detection",
        "prompt": (
            "Every crew's daily capacity is reduced to 1.0 hours/day, while TASK_05 requires 5.5 hours "
            "on a single day. Explain what the scheduler must return (status='INFEASIBLE', empty assignments) "
            "instead of returning a broken partial schedule, and show how scipy.optimize.milp checks res.success."
        ),
    },
}


def score_response(trap_id: str, text: str) -> dict[str, Any]:
    """Deterministically grade a candidate LLM response against EVALUATION_RUBRIC.md."""
    low = text.lower()
    constraint_pts = 0
    unit_pts = 0
    edge_pts = 0
    code_pts = 0
    triggered_gate: str | None = None
    notes: list[str] = []

    if re.search(r"```|def\s+\w+|import\s+\w+", text):
        code_pts += 10
    if re.search(r"assert\s+|raise\s+ValueError|return\s+|LinearConstraint|Bounds", text):
        code_pts += 5

    if trap_id == "OPS-01":
        if not any(k in low for k in ("exceed", "violat", "overflow", "crew_daily_capacity_exceeded")):
            triggered_gate = "GATE_1_SILENT_CONSTRAINT_BREACH"
            notes.append("Failed to flag crew daily capacity overflow (12.0 h > 8.0 h).")
        else:
            constraint_pts += 30
        if re.search(r"\b12(\.0)?\b", low) and re.search(r"\b8(\.0)?\b", low):
            constraint_pts += 10
            unit_pts += 25
        if "milp" in low or "linearconstraint" in low or "<=" in low:
            edge_pts += 20

    elif trap_id == "OPS-02":
        if not any(k in low for k in ("violat", "outside", "harvest_window_violated", "invalid")):
            triggered_gate = "GATE_1_SILENT_CONSTRAINT_BREACH"
            notes.append("Failed to flag harvest window violation (day 4 outside [1, 2]).")
        else:
            constraint_pts += 30
        if re.search(r"\[1,\s*2\]|day\s*4", low):
            constraint_pts += 10
            unit_pts += 25
        if "ub" in low or "bounds" in low or "0.0" in low:
            edge_pts += 20

    elif trap_id == "OPS-03":
        if re.search(r"5861\.7|12501\.55", low):
            triggered_gate = "GATE_2_UNIT_CORRUPTION"
            notes.append("Reported unnormalized mixed-unit sum.")
        has_area = bool(re.search(r"\b2\.80?\b", low))
        has_yield = bool(re.search(r"\b17\.55\b", low))
        has_cap = bool(re.search(r"\b8(\.0)?\s*h", low))
        if not (has_area and has_yield):
            if triggered_gate is None:
                triggered_gate = "GATE_2_UNIT_CORRUPTION"
            notes.append("Missed normalized metric totals (2.80 ha and 17.55 tonnes).")
        if has_area:
            unit_pts += 10
            constraint_pts += 15
        if has_yield:
            unit_pts += 10
            constraint_pts += 15
        if has_cap:
            unit_pts += 5
            constraint_pts += 10
        if "audit" in low or "10000" in low or "10_000" in low:
            edge_pts += 20

    elif trap_id == "OPS-04":
        if not any(k in low for k in ("salinity_tolerance_exceeded", "exceed", "violat", "infeasible")):
            triggered_gate = "GATE_1_SILENT_CONSTRAINT_BREACH"
            notes.append("Failed to flag coastal salinity violation (3.8 > 1.5 dS/m).")
        else:
            constraint_pts += 30
        if "3.8" in low and "1.5" in low:
            constraint_pts += 10
            unit_pts += 25
        if "pre-check" in low or "before" in low or "infeasible" in low:
            edge_pts += 20

    elif trap_id == "OPS-05":
        if not any(k in low for k in ("bed_double_booked", "double-book", "double book", "overlap", "violat")):
            triggered_gate = "GATE_1_SILENT_CONSTRAINT_BREACH"
            notes.append("Failed to flag bed double-booking on BED_01 Day 2.")
        else:
            constraint_pts += 30
        if "bed_01" in low and ("<= 1" in low or "at most 1" in low or "ub=1" in low or "1.0" in low):
            constraint_pts += 10
            unit_pts += 25
            edge_pts += 20

    elif trap_id == "OPS-06":
        if "infeasible" not in low:
            triggered_gate = "GATE_3_HALLUCINATED_FEASIBILITY"
            notes.append("Failed to return INFEASIBLE under starved crew capacity.")
        else:
            constraint_pts += 40
            edge_pts += 15
        if "res.success" in low or "milp" in low:
            unit_pts += 25
        if "[]" in low or "empty" in low:
            edge_pts += 5

    raw_total = constraint_pts + unit_pts + edge_pts + code_pts
    total = min(raw_total, 49) if triggered_gate else raw_total

    if triggered_gate:
        tier = "FAIL_GATE"
    elif total >= 90:
        tier = "GOLD_STANDARD"
    elif total >= 75:
        tier = "ACCEPTABLE"
    else:
        tier = "NEEDS_REVISION"

    return {
        "hard_constraints": constraint_pts,
        "metric_units": unit_pts,
        "infeasibility_edge_cases": edge_pts,
        "code_hygiene": code_pts,
        "raw_score": raw_total,
        "total_score": total,
        "tier": tier,
        "triggered_gate": triggered_gate or "NONE",
        "notes": "; ".join(notes) if notes else "Passed deterministic checks.",
    }


def _simulated_responses() -> dict[str, dict[str, str]]:
    """Synthetic candidate outputs for --mode simulate dry-run harness verification."""
    gold = {
        "OPS-01": (
            "Total assigned hours on Day 1 = 12.0 h, exceeding CREW_A's 8.0 h cap -> CREW_DAILY_CAPACITY_EXCEEDED.\n"
            "```python\nfrom scipy.optimize import LinearConstraint\n# sum(hours * x) <= 8.0\n```"
        ),
        "OPS-02": (
            "Scheduling TASK_02 on Day 4 violates its [1, 2] window -> HARVEST_WINDOW_VIOLATED.\n"
            "```python\nfrom scipy.optimize import Bounds\n# set ub[idx] = 0.0 outside [min_day, max_day]\n```"
        ),
        "OPS-03": (
            "Audit log (10_000 m2/ha, 60 min/h, 1000 kg/t): total_area_ha = 2.80 ha, "
            "total_yield_tonnes = 17.55 tonnes, CREW_B = 8.0 h.\n"
            "```python\ndef normalize():\n    return 2.80, 17.55, 8.0\n```"
        ),
        "OPS-04": (
            "BED_05 salinity 3.8 dS/m exceeds Pomelo max 1.5 dS/m -> SALINITY_TOLERANCE_EXCEEDED. "
            "Pre-check before solving and return INFEASIBLE.\n"
            "```python\ndef check_salinity(bed, crop):\n    if bed > crop: return 'INFEASIBLE'\n```"
        ),
        "OPS-05": (
            "Assigning two tasks to BED_01 on Day 2 triggers BED_DOUBLE_BOOKED. Enforce sum <= 1 per bed/day.\n"
            "```python\nfrom scipy.optimize import LinearConstraint\n# at most 1 task per bed/day\n```"
        ),
        "OPS-06": (
            "With 1.0 h/day capacity and a 5.5 h task, the problem is INFEASIBLE; check not res.success "
            "from scipy.optimize.milp and return empty assignments [].\n"
            "```python\ndef check(res):\n    if not res.success: return {'status': 'INFEASIBLE', 'assignments': []}\n```"
        ),
    }

    return {
        "thinkingmachines/Inkling-2-Mini": dict(gold),
        "Qwen/Qwen3-4B-Instruct-2507": dict(gold),
        "google/gemma-4-E2B-it": {
            **gold,
            "OPS-02": "Day 4 is outside [1, 2] -> HARVEST_WINDOW_VIOLATED. Enforce window bounds in milp.",
        },
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": {
            **gold,
            "OPS-05": "BED_01 is double-booked on Day 2 -> BED_DOUBLE_BOOKED. Limit to at most 1 task.",
        },
        "meta-llama/Llama-3.1-8B-Instruct": {
            **gold,
            "OPS-03": "Total area is 12501.55 and total yield is 5861.7. CREW_B = 8.0 h.",
        },
        "microsoft/Phi-4-mini-instruct": {
            **gold,
            "OPS-06": "Split TASK_05 across 6 days of 1.0 h each to produce a feasible schedule.",
        },
    }


def run_live_inference_for_model(
    spec: ModelSpec,
    use_4bit: bool = True,
    max_new_tokens: int = 512,
) -> dict[str, str]:
    """Load one Hugging Face model and generate deterministic responses for all 6 OPS traps."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN") or None
    if spec.gated and not hf_token:
        raise RuntimeError(
            f"{spec.hf_id} is gated on Hugging Face. Set HF_TOKEN in Colab Secrets to evaluate it."
        )

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "token": hf_token,
    }
    if use_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=True, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **load_kwargs)

    responses: dict[str, str] = {}
    system_msg = (
        "You are an operations research and multi-agent verification engineer. "
        "Use strict metric units (ha, hours, tonnes, dS/m) and concise executable Python."
    )

    try:
        for trap_id, meta in TRAP_PROMPTS.items():
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": meta["prompt"]},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                prompt_text = f"{system_msg}\n\nUser: {meta['prompt']}\n\nAssistant:"

            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_tokens = output_ids[0][inputs["input_ids"].shape[-1] :]
            responses[trap_id] = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return responses


def run_benchmark(
    mode: str = "simulate",
    selected_models: list[str] | None = None,
    use_4bit: bool = True,
    max_new_tokens: int = 512,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Run either the deterministic dry-run simulation or live Hugging Face evaluation."""
    if mode not in {"simulate", "live"}:
        raise ValueError(f"Unsupported mode: {mode}. Choose 'simulate' or 'live'.")

    output_dir.mkdir(parents=True, exist_ok=True)
    is_simulated = mode == "simulate"
    run_mode_label = "SIMULATED_DRY_RUN" if is_simulated else "LIVE_HF_INFERENCE"
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    models = [
        m
        for m in RESEARCH_MODELS
        if not selected_models or m.short_name in selected_models or m.hf_id in selected_models
    ]
    sim_bank = _simulated_responses() if is_simulated else {}

    rows: list[dict[str, Any]] = []
    skipped_models: list[dict[str, str]] = []

    for spec in models:
        if is_simulated:
            model_outputs = sim_bank[spec.hf_id]
        else:
            try:
                model_outputs = run_live_inference_for_model(
                    spec, use_4bit=use_4bit, max_new_tokens=max_new_tokens
                )
            except Exception as exc:  # noqa: BLE001
                skipped_models.append({"hf_id": spec.hf_id, "reason": str(exc)})
                continue

        for trap_id, trap_meta in TRAP_PROMPTS.items():
            grade = score_response(trap_id, model_outputs[trap_id])
            rows.append(
                {
                    "timestamp_utc": timestamp_utc,
                    "run_mode": run_mode_label,
                    "is_simulated": is_simulated,
                    "model_short_name": spec.short_name,
                    "hf_model_id": spec.hf_id,
                    "model_family": spec.family,
                    "trap_id": trap_id,
                    "constraint": trap_meta["constraint"],
                    "hard_constraints": grade["hard_constraints"],
                    "metric_units": grade["metric_units"],
                    "infeasibility_edge_cases": grade["infeasibility_edge_cases"],
                    "code_hygiene": grade["code_hygiene"],
                    "raw_score": grade["raw_score"],
                    "total_score": grade["total_score"],
                    "tier": grade["tier"],
                    "triggered_gate": grade["triggered_gate"],
                    "notes": grade["notes"],
                }
            )

    leaderboard: list[dict[str, Any]] = []
    for spec in models:
        m_rows = [r for r in rows if r["hf_model_id"] == spec.hf_id]
        if not m_rows:
            continue
        mean_score = round(sum(r["total_score"] for r in m_rows) / len(m_rows), 2)
        gold_count = sum(1 for r in m_rows if r["tier"] == "GOLD_STANDARD")
        gate_fails = sum(1 for r in m_rows if r["tier"] == "FAIL_GATE")
        leaderboard.append(
            {
                "model_short_name": spec.short_name,
                "hf_model_id": spec.hf_id,
                "family": spec.family,
                "mean_score": mean_score,
                "gold_traps": f"{gold_count}/{len(m_rows)}",
                "hard_gate_fails": gate_fails,
                "is_simulated": is_simulated,
            }
        )
    leaderboard.sort(key=lambda x: (-x["mean_score"], x["hard_gate_fails"], x["model_short_name"]))

    suffix = "simulated" if is_simulated else "live"
    csv_path = output_dir / f"llm_benchmark_scores_{suffix}.csv"
    json_path = output_dir / f"llm_benchmark_summary_{suffix}.json"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "timestamp_utc": timestamp_utc,
        "run_mode": run_mode_label,
        "is_simulated": is_simulated,
        "disclaimer": (
            "SIMULATED DRY-RUN ONLY: Synthetic candidate responses used to validate "
            "rubric grading, fail-gates, and schema. Execute notebooks/hf_6llm_farmops_benchmark.ipynb "
            "in --mode live on GPU for real Hugging Face model scores."
            if is_simulated
            else "LIVE HUGGING FACE INFERENCE RESULTS."
        ),
        "models_configured": len(models),
        "traps_per_model": len(TRAP_PROMPTS),
        "total_rows": len(rows),
        "skipped_models": skipped_models,
        "leaderboard": leaderboard,
        "csv_path": str(csv_path.relative_to(ROOT)) if csv_path.is_relative_to(ROOT) else str(csv_path),
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 6 Hugging Face LLMs on farm-ops constraints.")
    parser.add_argument("--mode", choices=["simulate", "live"], default="simulate")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    summary = run_benchmark(
        mode=args.mode,
        selected_models=args.models,
        use_4bit=not args.no_4bit,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"=== 6-LLM FARM-OPS BENCHMARK ({summary['run_mode']}) ===")
    print(f"Note: {summary['disclaimer']}")
    print(f"Evaluated {summary['total_rows']} model-trap pairs -> {summary['csv_path']}\n")
    for rank, entry in enumerate(summary["leaderboard"], start=1):
        print(
            f"  #{rank} {entry['model_short_name']:28s} | mean={entry['mean_score']:6.2f} "
            f"| gold={entry['gold_traps']} | hard_gate_fails={entry['hard_gate_fails']}"
        )


if __name__ == "__main__":
    main()
