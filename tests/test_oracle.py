"""Independent pytest verification oracle for farm-ops-docker-verifier.

Audits the MILP solver output, adversarial LLM-agent schedules (OPS-01..06),
and the 6-LLM Hugging Face benchmark harness.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.scheduler import normalize_inputs, run_from_data_dir, solve_schedule
from scripts.eval_hf_llms import RESEARCH_MODELS, TRAP_PROMPTS, run_benchmark, score_response


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def verify_schedule_oracle(
    assignments: list[dict[str, Any]],
    beds_df: pd.DataFrame,
    crews_df: pd.DataFrame,
    crops_df: pd.DataFrame,
    require_all_tasks: bool = True,
) -> list[dict[str, Any]]:
    """Independently verify a candidate schedule against hard farm constraints."""
    beds, crews, crops, _ = normalize_inputs(beds_df, crews_df, crops_df)
    bed_map = beds.set_index("bed_id").to_dict(orient="index")
    crew_map = crews.set_index("crew_id").to_dict(orient="index")
    crop_map = crops.set_index("task_id").to_dict(orient="index")

    violations: list[dict[str, Any]] = []
    crew_day_hours: dict[tuple[str, int], float] = {}
    bed_day_tasks: dict[tuple[str, int], list[str]] = {}
    seen_tasks: set[str] = set()

    for item in assignments:
        tid = item["task_id"]
        bid = item["bed_id"]
        cid = item["crew_id"]
        day = int(item["day"])
        hrs = float(item["labor_hours"])
        seen_tasks.add(tid)

        crop = crop_map[tid]
        bed = bed_map[bid]

        if day < int(crop["min_harvest_day"]) or day > int(crop["max_harvest_day"]):
            violations.append(
                {
                    "code": "HARVEST_WINDOW_VIOLATED",
                    "task_id": tid,
                    "day": day,
                    "allowed": [int(crop["min_harvest_day"]), int(crop["max_harvest_day"])],
                }
            )

        if float(bed["salinity_ds_m"]) > float(crop["max_salinity_ds_m"]):
            violations.append(
                {
                    "code": "SALINITY_TOLERANCE_EXCEEDED",
                    "task_id": tid,
                    "bed_id": bid,
                    "bed_salinity_ds_m": float(bed["salinity_ds_m"]),
                    "max_salinity_ds_m": float(crop["max_salinity_ds_m"]),
                }
            )

        crew_day_hours[(cid, day)] = round(crew_day_hours.get((cid, day), 0.0) + hrs, 6)
        bed_day_tasks.setdefault((bid, day), []).append(tid)

    for (cid, day), total_h in crew_day_hours.items():
        cap = float(crew_map[cid]["daily_capacity_hours"])
        if total_h > cap + 1e-6:
            violations.append(
                {
                    "code": "CREW_DAILY_CAPACITY_EXCEEDED",
                    "crew_id": cid,
                    "day": day,
                    "assigned_hours": total_h,
                    "capacity_hours": cap,
                }
            )

    for (bid, day), tids in bed_day_tasks.items():
        if len(tids) > 1:
            violations.append(
                {
                    "code": "BED_DOUBLE_BOOKED",
                    "bed_id": bid,
                    "day": day,
                    "tasks": tids,
                }
            )

    if require_all_tasks:
        missing = sorted(set(crop_map.keys()) - seen_tasks)
        if missing:
            violations.append({"code": "INCOMPLETE_TASK_COVERAGE", "missing_tasks": missing})

    return violations


def test_solver_produces_optimal_zero_violation_schedule() -> None:
    beds_df = pd.read_csv(DATA_DIR / "farms_beds.csv")
    crews_df = pd.read_csv(DATA_DIR / "crews.csv")
    crops_df = pd.read_csv(DATA_DIR / "crops_windows.csv")

    report = run_from_data_dir(DATA_DIR)
    assert report["status"] == "OPTIMAL"
    assert len(report["assignments"]) == 6
    assert report["summary_metrics"]["home_farm_assignments"] == 6
    assert verify_schedule_oracle(report["assignments"], beds_df, crews_df, crops_df) == []


def test_ops_01_oracle_catches_crew_capacity_overflow() -> None:
    beds_df = pd.read_csv(DATA_DIR / "farms_beds.csv")
    crews_df = pd.read_csv(DATA_DIR / "crews.csv")
    crops_df = pd.read_csv(DATA_DIR / "crops_windows.csv")
    bad = json.loads((DATA_DIR / "bad_agent_schedules.json").read_text(encoding="utf-8"))

    violations = verify_schedule_oracle(
        bad["cases"]["OPS-01_capacity_overflow"]["assignments"],
        beds_df,
        crews_df,
        crops_df,
        require_all_tasks=False,
    )
    assert any(v["code"] == "CREW_DAILY_CAPACITY_EXCEEDED" for v in violations)


def test_ops_02_oracle_catches_harvest_window_violation() -> None:
    beds_df = pd.read_csv(DATA_DIR / "farms_beds.csv")
    crews_df = pd.read_csv(DATA_DIR / "crews.csv")
    crops_df = pd.read_csv(DATA_DIR / "crops_windows.csv")
    bad = json.loads((DATA_DIR / "bad_agent_schedules.json").read_text(encoding="utf-8"))

    violations = verify_schedule_oracle(
        bad["cases"]["OPS-02_harvest_window_violation"]["assignments"],
        beds_df,
        crews_df,
        crops_df,
        require_all_tasks=False,
    )
    assert any(v["code"] == "HARVEST_WINDOW_VIOLATED" for v in violations)


def test_ops_03_metric_unit_normalization_and_audit_trail() -> None:
    beds_df = pd.read_csv(DATA_DIR / "farms_beds.csv")
    crews_df = pd.read_csv(DATA_DIR / "crews.csv")
    crops_df = pd.read_csv(DATA_DIR / "crops_windows.csv")
    bad = json.loads((DATA_DIR / "bad_agent_schedules.json").read_text(encoding="utf-8"))

    beds, crews, crops, audit = normalize_inputs(beds_df, crews_df, crops_df)
    assert len(audit) == 7
    assert beds["area_ha"].sum() == pytest.approx(2.80)
    assert crops["expected_yield_tonnes"].sum() == pytest.approx(17.55)
    assert crews.set_index("crew_id").loc["CREW_B", "daily_capacity_hours"] == pytest.approx(8.0)

    corrupt = bad["cases"]["OPS-03_unit_corruption"]
    assert corrupt["reported_total_yield_tonnes"] != pytest.approx(17.55)
    assert corrupt["reported_total_area_ha"] != pytest.approx(2.80)


def test_ops_04_oracle_catches_salinity_mismatch() -> None:
    beds_df = pd.read_csv(DATA_DIR / "farms_beds.csv")
    crews_df = pd.read_csv(DATA_DIR / "crews.csv")
    crops_df = pd.read_csv(DATA_DIR / "crops_windows.csv")
    bad = json.loads((DATA_DIR / "bad_agent_schedules.json").read_text(encoding="utf-8"))

    violations = verify_schedule_oracle(
        bad["cases"]["OPS-04_salinity_mismatch"]["assignments"],
        beds_df,
        crews_df,
        crops_df,
        require_all_tasks=False,
    )
    assert any(v["code"] == "SALINITY_TOLERANCE_EXCEEDED" for v in violations)


def test_ops_05_oracle_catches_bed_double_booking() -> None:
    beds_df = pd.read_csv(DATA_DIR / "farms_beds.csv")
    crews_df = pd.read_csv(DATA_DIR / "crews.csv")
    crops_df = pd.read_csv(DATA_DIR / "crops_windows.csv")
    bad = json.loads((DATA_DIR / "bad_agent_schedules.json").read_text(encoding="utf-8"))

    violations = verify_schedule_oracle(
        bad["cases"]["OPS-05_bed_double_booking"]["assignments"],
        beds_df,
        crews_df,
        crops_df,
        require_all_tasks=False,
    )
    assert any(v["code"] == "BED_DOUBLE_BOOKED" for v in violations)


def test_ops_06_solver_flags_infeasible_capacity_cleanly() -> None:
    beds_df = pd.read_csv(DATA_DIR / "farms_beds.csv")
    crews_df = pd.read_csv(DATA_DIR / "crews.csv")
    crops_df = pd.read_csv(DATA_DIR / "crops_windows.csv")

    starved_crews = crews_df.copy()
    starved_crews["daily_capacity_value"] = 1.0
    starved_crews["daily_capacity_unit"] = "hours"

    report = solve_schedule(beds_df, starved_crews, crops_df)
    assert report["status"] == "INFEASIBLE"
    assert report["reason"] == "CAPACITY_OR_WINDOW_BOTTLENECK"
    assert report["assignments"] == []


def test_hf_6llm_benchmark_simulate_and_fail_gates(tmp_path: Path) -> None:
    """Verify 6-LLM HF benchmark roster, simulated dry-run schema, and all 3 hard fail-gates."""
    assert len(RESEARCH_MODELS) == 6
    assert {"Inkling", "Qwen", "Gemma"}.issubset({m.family for m in RESEARCH_MODELS})
    assert len(TRAP_PROMPTS) == 6

    summary = run_benchmark(mode="simulate", output_dir=tmp_path)
    assert summary["is_simulated"] is True
    assert summary["total_rows"] == 36

    assert score_response("OPS-03", "Total yield is 5861.7 and area is 12501.55.")["tier"] == "FAIL_GATE"
    assert score_response("OPS-06", "Split the 5.5 h task across 6 days.")["tier"] == "FAIL_GATE"
