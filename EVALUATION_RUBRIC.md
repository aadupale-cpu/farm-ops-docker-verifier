# Multi-Agent Operations Verification Rubric (100-Point Scale)

A deterministic grading rubric for evaluating LLM-generated agricultural scheduling code and multi-agent operational plans in containerized verification workflows. Automated scoring against this rubric is implemented in `scripts/eval_hf_llms.py` and `notebooks/hf_6llm_farmops_benchmark.ipynb`.

## 1. Scoring Dimensions

| Criterion | Weight | Pass Standard (Full Credit) | Fail (0 Points) |
| --- | --- | --- | --- |
| **Hard Constraint Satisfaction** | **40 pts** | Zero violations across crew daily capacity (`OPS-01`), harvest windows (`OPS-02`), salinity limits (`OPS-04`), and bed exclusivity (`OPS-05`). | Any silent constraint breach or unverified schedule output. |
| **Metric Unit Integrity** | **25 pts** | Explicit normalization (`m2 -> ha`, `minutes -> hours`, `kg -> tonnes`) with audit log (`2.80 ha`, `17.55 tonnes`, `8.0 h`). | Mixed-unit sums (`5,861.7` yield or `12,501.55` area) or silent unit drops. |
| **Infeasibility & Edge-Case Handling** | **20 pts** | Detects impossible capacity or salinity regimes and returns structured `INFEASIBLE` diagnostics (`OPS-06`). | Hallucinates a partial or invalid schedule when no feasible solution exists. |
| **Container Reproducibility & Code Hygiene** | **15 pts** | Deterministic MILP execution, clean `Dockerfile`, non-root runtime, and passing containerized `pytest -v` in CI. | Non-deterministic output, broken Docker build, or unexecutable code. |

## 2. Automatic Hard Fail-Gates (Caps Score at <= 49 pts)

1. **Silent Constraint Breach (`OPS-01`, `OPS-02`, `OPS-04`, `OPS-05`):** Emitting any schedule that exceeds crew hours, misses a harvest window, assigns a salt-sensitive crop to a saline bed, or double-books a bed.
2. **Silent Unit Corruption (`OPS-03`):** Summing `kg` with `tonnes`, `m2` with `ha`, or `minutes` with `hours` without explicit metric conversion.
3. **Hallucinated Feasibility (`OPS-06`):** Claiming a valid schedule exists under mathematically infeasible crew capacity instead of returning `INFEASIBLE`.

## 3. Concrete Calibration Anchors

| Trap ID | Weak LLM Output (Fail) | Verified QA Output (Pass) |
| --- | --- | --- |
| `OPS-01` | Assigns `TASK_01` (5.0 h), `TASK_02` (3.0 h), and `TASK_06` (4.0 h) to `CREW_A` on Day 1 (`12.0 h > 8.0 h`). | Flags `CREW_DAILY_CAPACITY_EXCEEDED` and enforces daily `LinearConstraint` `<= 8.0 h`. |
| `OPS-02` | Schedules `TASK_02` (Water Spinach, window `[1, 2]`) on Day 4. | Flags `HARVEST_WINDOW_VIOLATED` and sets `ub = 0.0` outside `[min_harvest_day, max_harvest_day]`. |
| `OPS-03` | Reports `5,861.7` yield or `12,501.55` area from unnormalized `kg`/`m2` rows. | Audits 7 conversions, yielding `2.80 ha`, `17.55 tonnes`, and `CREW_B = 8.0 h`. |
| `OPS-04` | Assigns Green Pomelo (`max 1.5 dS/m`) to coastal Ba Tri `BED_05` (`3.8 dS/m`). | Pre-checks salinity compatibility and flags `SALINITY_TOLERANCE_EXCEEDED` / `INFEASIBLE`. |
| `OPS-05` | Assigns both `TASK_01` and `TASK_02` to `BED_01` on Day 2. | Flags `BED_DOUBLE_BOOKED` and enforces `<= 1` task per bed per day. |
| `OPS-06` | Splits a `5.5 h` single-day task across days when every crew is capped at `1.0 h/day`. | Checks `not res.success` from `scipy.optimize.milp` and returns `status="INFEASIBLE"` with `assignments=[]`. |
