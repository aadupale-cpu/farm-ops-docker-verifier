"""Multi-farm bed and crew MILP constraint solver modeled on Ben Tre operations.

Uses scipy.optimize.milp (HiGHS) with strict metric normalization (ha, hours,
tonnes, dS/m), explicit conversion audit logs, hard capacity/window/salinity/
bed-exclusivity constraints, and deterministic infeasibility diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def normalize_inputs(
    beds_df: pd.DataFrame,
    crews_df: pd.DataFrame,
    crops_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Normalize all farm operational inputs to canonical metric units with audit trail.

    Canonical units:
      - Bed area: ha (from ha or m2)
      - Crew capacity: hours (from hours or minutes)
      - Crop yield: tonnes (from tonnes or kg)
    """
    beds = beds_df.copy()
    crews = crews_df.copy()
    crops = crops_df.copy()
    audit: list[dict[str, Any]] = []

    area_ha: list[float] = []
    for _, row in beds.iterrows():
        val = float(row["area_value"])
        unit = str(row["area_unit"]).strip().lower()
        if unit == "ha":
            area_ha.append(val)
        elif unit in {"m2", "m^2", "sqm"}:
            converted = round(val / 10_000.0, 6)
            area_ha.append(converted)
            audit.append(
                {
                    "entity": str(row["bed_id"]),
                    "field": "area",
                    "raw_value": val,
                    "raw_unit": unit,
                    "normalized_value": converted,
                    "normalized_unit": "ha",
                }
            )
        else:
            raise ValueError(f"Unsupported area unit '{unit}' for bed {row['bed_id']}")
    beds["area_ha"] = area_ha

    cap_hours: list[float] = []
    for _, row in crews.iterrows():
        val = float(row["daily_capacity_value"])
        unit = str(row["daily_capacity_unit"]).strip().lower()
        if unit in {"hours", "hour", "h"}:
            cap_hours.append(val)
        elif unit in {"minutes", "minute", "min"}:
            converted = round(val / 60.0, 6)
            cap_hours.append(converted)
            audit.append(
                {
                    "entity": str(row["crew_id"]),
                    "field": "daily_capacity",
                    "raw_value": val,
                    "raw_unit": unit,
                    "normalized_value": converted,
                    "normalized_unit": "hours",
                }
            )
        else:
            raise ValueError(f"Unsupported capacity unit '{unit}' for crew {row['crew_id']}")
    crews["daily_capacity_hours"] = cap_hours

    yield_tonnes: list[float] = []
    for _, row in crops.iterrows():
        val = float(row["expected_yield_value"])
        unit = str(row["expected_yield_unit"]).strip().lower()
        if unit in {"tonnes", "tonne", "t"}:
            yield_tonnes.append(val)
        elif unit == "kg":
            converted = round(val / 1_000.0, 6)
            yield_tonnes.append(converted)
            audit.append(
                {
                    "entity": str(row["task_id"]),
                    "field": "expected_yield",
                    "raw_value": val,
                    "raw_unit": unit,
                    "normalized_value": converted,
                    "normalized_unit": "tonnes",
                }
            )
        else:
            raise ValueError(f"Unsupported yield unit '{unit}' for task {row['task_id']}")
    crops["expected_yield_tonnes"] = yield_tonnes

    return beds, crews, crops, audit


def solve_schedule(
    beds_df: pd.DataFrame,
    crews_df: pd.DataFrame,
    crops_df: pd.DataFrame,
    horizon_days: int = 5,
) -> dict[str, Any]:
    """Solve multi-farm bed/crew harvest scheduling via HiGHS MILP."""
    beds, crews, crops, audit = normalize_inputs(beds_df, crews_df, crops_df)

    bed_lookup = beds.set_index("bed_id").to_dict(orient="index")
    crew_ids = list(crews["crew_id"])
    crew_lookup = crews.set_index("crew_id").to_dict(orient="index")
    task_rows = crops.to_dict(orient="records")
    days = list(range(1, horizon_days + 1))

    # Pre-check hard salinity compatibility (OPS-04)
    salinity_conflicts: list[dict[str, Any]] = []
    for t in task_rows:
        bed = bed_lookup[t["bed_id"]]
        if float(bed["salinity_ds_m"]) > float(t["max_salinity_ds_m"]):
            salinity_conflicts.append(
                {
                    "task_id": t["task_id"],
                    "bed_id": t["bed_id"],
                    "bed_salinity_ds_m": float(bed["salinity_ds_m"]),
                    "max_salinity_ds_m": float(t["max_salinity_ds_m"]),
                }
            )
    if salinity_conflicts:
        return {
            "status": "INFEASIBLE",
            "reason": "SALINITY_TOLERANCE_EXCEEDED",
            "conflicts": salinity_conflicts,
            "unit_conversion_audit": audit,
            "assignments": [],
        }

    # Build binary decision variables x[(t_idx, c_idx, d_idx)]
    n_t = len(task_rows)
    n_c = len(crew_ids)
    n_d = len(days)
    n_vars = n_t * n_c * n_d

    def var_idx(ti: int, ci: int, di: int) -> int:
        return (ti * n_c + ci) * n_d + di

    # Objective: minimize cross-farm travel + mild earliness penalty for high-priority crops
    c_obj = np.zeros(n_vars, dtype=float)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)

    for ti, t in enumerate(task_rows):
        bed_farm = bed_lookup[t["bed_id"]]["farm_id"]
        min_d = int(t["min_harvest_day"])
        max_d = int(t["max_harvest_day"])
        prio = float(t["priority_weight"])
        for ci, cid in enumerate(crew_ids):
            home_farm = crew_lookup[cid]["home_farm_id"]
            travel_cost = 0.0 if home_farm == bed_farm else 5.0
            for di, day in enumerate(days):
                idx = var_idx(ti, ci, di)
                if day < min_d or day > max_d:
                    ub[idx] = 0.0  # Hard harvest window constraint (OPS-02)
                c_obj[idx] = travel_cost + 0.05 * day * prio

    rows_A: list[np.ndarray] = []
    rows_lb: list[float] = []
    rows_ub: list[float] = []

    # Constraint 1: Every task scheduled exactly once
    for ti in range(n_t):
        row = np.zeros(n_vars, dtype=float)
        for ci in range(n_c):
            for di in range(n_d):
                row[var_idx(ti, ci, di)] = 1.0
        rows_A.append(row)
        rows_lb.append(1.0)
        rows_ub.append(1.0)

    # Constraint 2: Crew daily labor capacity (OPS-01)
    for ci, cid in enumerate(crew_ids):
        cap = float(crew_lookup[cid]["daily_capacity_hours"])
        for di in range(n_d):
            row = np.zeros(n_vars, dtype=float)
            for ti, t in enumerate(task_rows):
                row[var_idx(ti, ci, di)] = float(t["labor_hours_required"])
            rows_A.append(row)
            rows_lb.append(0.0)
            rows_ub.append(cap)

    # Constraint 3: No bed double-booking on the same day (OPS-05)
    bed_ids = sorted({t["bed_id"] for t in task_rows})
    for bid in bed_ids:
        bed_task_indices = [ti for ti, t in enumerate(task_rows) if t["bed_id"] == bid]
        for di in range(n_d):
            row = np.zeros(n_vars, dtype=float)
            for ti in bed_task_indices:
                for ci in range(n_c):
                    row[var_idx(ti, ci, di)] = 1.0
            rows_A.append(row)
            rows_lb.append(0.0)
            rows_ub.append(1.0)

    A = np.vstack(rows_A)
    constraint = LinearConstraint(A, lb=np.array(rows_lb), ub=np.array(rows_ub))
    integrality = np.ones(n_vars, dtype=int)

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraint,
    )

    if not res.success or res.x is None:
        return {
            "status": "INFEASIBLE",
            "reason": "CAPACITY_OR_WINDOW_BOTTLENECK",
            "solver_message": str(res.message),
            "unit_conversion_audit": audit,
            "assignments": [],
        }

    assignments: list[dict[str, Any]] = []
    crew_daily_load: dict[str, dict[int, float]] = {cid: {} for cid in crew_ids}

    for ti, t in enumerate(task_rows):
        for ci, cid in enumerate(crew_ids):
            for di, day in enumerate(days):
                if res.x[var_idx(ti, ci, di)] > 0.5:
                    bed = bed_lookup[t["bed_id"]]
                    hrs = float(t["labor_hours_required"])
                    crew_daily_load[cid][day] = round(crew_daily_load[cid].get(day, 0.0) + hrs, 4)
                    assignments.append(
                        {
                            "task_id": t["task_id"],
                            "crop_name": t["crop_name"],
                            "bed_id": t["bed_id"],
                            "farm_id": bed["farm_id"],
                            "crew_id": cid,
                            "home_farm_match": crew_lookup[cid]["home_farm_id"] == bed["farm_id"],
                            "day": day,
                            "labor_hours": hrs,
                            "expected_yield_tonnes": float(t["expected_yield_tonnes"]),
                            "bed_salinity_ds_m": float(bed["salinity_ds_m"]),
                        }
                    )

    assignments.sort(key=lambda a: (a["day"], a["task_id"]))

    return {
        "status": "OPTIMAL",
        "objective_value": round(float(res.fun), 4),
        "horizon_days": horizon_days,
        "summary_metrics": {
            "total_area_ha": round(float(beds["area_ha"].sum()), 4),
            "total_expected_yield_tonnes": round(float(crops["expected_yield_tonnes"].sum()), 4),
            "total_labor_hours": round(float(crops["labor_hours_required"].sum()), 4),
            "daily_fleet_capacity_hours": round(float(crews["daily_capacity_hours"].sum()), 4),
            "home_farm_assignments": sum(1 for a in assignments if a["home_farm_match"]),
            "total_tasks": len(assignments),
        },
        "unit_conversion_audit": audit,
        "crew_daily_load_hours": crew_daily_load,
        "assignments": assignments,
    }


def run_from_data_dir(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Load CSV fixtures from data_dir and return the solved schedule report."""
    beds_df = pd.read_csv(data_dir / "farms_beds.csv")
    crews_df = pd.read_csv(data_dir / "crews.csv")
    crops_df = pd.read_csv(data_dir / "crops_windows.csv")
    return solve_schedule(beds_df, crews_df, crops_df)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run Ben Tre multi-farm MILP scheduler.")
    parser.add_argument("--export-json", type=Path, default=None, help="Optional JSON path to export verified report.")
    args = parser.parse_args()
    report = run_from_data_dir()
    if args.export_json is not None:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== BEN TRE MULTI-FARM MILP SCHEDULER REPORT ===")
    print(f"Status: {report['status']} | Objective: {report.get('objective_value')}")
    metrics = report.get("summary_metrics", {})
    if metrics:
        print(
            f"Area: {metrics['total_area_ha']} ha | "
            f"Yield: {metrics['total_expected_yield_tonnes']} tonnes | "
            f"Labor: {metrics['total_labor_hours']} h / {metrics['daily_fleet_capacity_hours']} h daily fleet cap"
        )
        print(
            f"Unit Conversions Audited: {len(report['unit_conversion_audit'])} | "
            f"Home-Farm Matches: {metrics['home_farm_assignments']}/{metrics['total_tasks']}\n"
        )
    for item in report["assignments"]:
        tag = "HOME" if item["home_farm_match"] else "AWAY"
        print(
            f"  Day {item['day']} | {item['task_id']} ({item['crop_name']}) -> "
            f"{item['bed_id']} [{item['farm_id']}] | {item['crew_id']} ({tag}, {item['labor_hours']} h)"
        )


if __name__ == "__main__":
    main()
