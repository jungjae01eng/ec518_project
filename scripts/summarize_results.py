"""Recompute the published MuCaR Stage 1 and PPO tables from portable counts.

Run from any directory. This offline analysis needs only the Python standard library.
"""

import csv
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "outputs" / "mucar_v3"


def grouped_rows(filename, key, groups):
    """Keep the recorded order within each run so gaps and duplicates are visible."""
    rows = defaultdict(list)
    with (RESULTS / filename).open(newline="") as stream:
        for row in csv.DictReader(stream):
            rows[row[key]].append(row)
    if set(rows) != set(groups):
        raise ValueError(f"{filename} has unexpected or missing groups: {list(rows)}")
    return rows


def iou(row, task):
    """Use the online zero-union convention. Lane counts already exclude unknown cells."""
    tp, fp, fn = (int(row[f"{task}_{field}"]) for field in ("tp", "fp", "fn"))
    if min(tp, fp, fn) < 0:
        raise ValueError(f"Negative {task} count")
    return tp / (tp + fp + fn) if tp + fp + fn else 0.0


def stage1():
    """Pool over scenes within each view count, then weight the six counts equally."""
    runs = grouped_rows("stage1_validation.csv", "weights", ("50/50", "70/30", "90/10"))
    if len({row["cohort_sha256"] for rows in runs.values() for row in rows}) != 1:
        raise ValueError("Stage 1 cohorts differ")
    print("B validation at 75,000 updates (%)")
    print("Loss     Vehicle    Lane    Six-view vehicle    Six-view lane")
    for weights, rows in runs.items():
        if len({(r["job"], r["checkpoint_sha256"], r["source_sha256"]) for r in rows}) != 1:
            raise ValueError(f"{weights} mixes checkpoint or validation identities")
        if [int(row["cameras"]) for row in rows] != list(range(1, 7)):
            raise ValueError(f"{weights} requires counts 1 through 6")
        if any((row["step"], row["scenes"], row["threshold"]) != ("75000", "1189", "0.4")
               for row in rows):
            raise ValueError(f"{weights} validation protocol changed")
        vehicle = [100 * iou(row, "vehicle") for row in rows]
        lane = [100 * iou(row, "lane") for row in rows]
        print(f"{weights}    {mean(vehicle):6.2f}  {mean(lane):6.2f}  "
              f"{vehicle[-1]:18.2f}  {lane[-1]:15.2f}")


def summarize_run(run, rows):
    """Check every decision and separate the reward denominator from measured IoU."""
    if len(rows) != 1296:
        raise ValueError(f"{run} requires 1,296 decisions")
    vehicle, lane, logged_lane, terminal = [], [], [], []
    previous = 0
    for step, row in enumerate(rows, 1):
        episode, position = divmod(step - 1, 6)
        recorded = tuple(int(row[k]) for k in ("timestep", "episode", "decision_in_episode"))
        if recorded != (step, episode + 1, position + 1):
            raise ValueError(f"Broken decision sequence in {run} at {step}")
        count = int(row["camera_count"])
        if count not in (previous, previous + 1) or int(row["pm_updates"]) != (2 if count else 0):
            raise ValueError(f"Invalid rig or adaptation count in {run} at {step}")
        previous = count
        if position == 5:
            terminal.append(count)
            previous = 0

        # Empty rigs earn zero without a capture. Missing lane support contributes
        # zero to the joint reward but is excluded from the supported lane mean.
        reward = 0.0
        if not count and any(value for key, value in row.items()
                             if key.startswith(("vehicle_", "lane_"))):
            raise ValueError(f"Unexpected capture on empty rig in {run} at {step}")
        if count:
            vehicle.append(iou(row, "vehicle"))
            known = int(row["lane_known_cells"])
            if not 0 <= known <= 40000 or sum(int(row[f"lane_{k}"]) for k in ("tp", "fp", "fn")) > known:
                raise ValueError(f"Inconsistent lane support in {run} at {step}")
            logged_lane.append(iou(row, "lane"))
            if known:
                lane.append(logged_lane[-1])
            reward = (vehicle[-1] + logged_lane[-1]) / 2 if run.endswith("_joint") else vehicle[-1]
        if not isclose(float(row["reward"]), reward, abs_tol=1e-7):
            raise ValueError(f"Reward mismatch in {run} at {step}")
    return len(vehicle), len(lane), mean(terminal), mean(vehicle), mean(lane), mean(logged_lane)


def adjusted_vehicle(runs):
    """Give every trajectory the same camera-count mix across nonempty captures."""
    frequencies = Counter()
    by_run = {}
    for run, rows in runs.items():
        scores = defaultdict(list)
        for row in rows:
            count = int(row["camera_count"])
            if count:
                scores[count].append(iou(row, "vehicle"))
                frequencies[count] += 1
        by_run[run] = scores

    # Empty bins would make a common weighting undefined for that run.
    print("\nVehicle IoU with the pooled camera-count distribution (%)")
    for run, scores in by_run.items():
        if scores.keys() != frequencies.keys():
            raise ValueError(f"Missing camera-count group in {run}")
        weighted = sum(n * mean(scores[k]) for k, n in frequencies.items())
        print(f"{run:12} {100 * weighted / sum(frequencies.values()):6.2f}")


def ppo():
    """Report single-seed TRAIN observations separately from frozen DEV references."""
    arms = ("70_vehicle", "70_joint", "90_vehicle", "90_joint")
    runs = grouped_rows("ppo_decisions.csv", "run", arms)
    print("\nTRAIN through decision 1,296 (IoU in %, terminal cameras per episode)")
    print("Run          Captures   Supported  Cameras  Vehicle    Lane  Lane incl. zeros")
    for run, rows in runs.items():
        captures, supported, cameras, vehicle, lane, logged = summarize_run(run, rows)
        print(f"{run:12} {captures:8} {supported:11} {cameras:8.2f} {100*vehicle:8.2f}"
              f" {100*lane:7.2f} {100*logged:17.2f}")

    adjusted_vehicle(runs)
    refs = grouped_rows("dev_references.csv", "run", arms)
    if len({row["cohort_sha256"] for rows in refs.values() for row in rows}) != 1:
        raise ValueError("Development cohorts differ")
    print("\nTown05 DEV at decision 1,296 (six-camera IoU in %)")
    print("Run          Fixed vehicle   Fixed lane   Random vehicle   Random lane")
    for run, rows in refs.items():
        if (len(rows) != 1 or rows[0]["scenes"] != "4" or rows[0]["split"] != "DEV"
                or rows[0]["threshold"] != "0.4"):
            raise ValueError(f"Invalid DEV endpoint for {run}")
        values = [100 * float(rows[0][f"{rig}_{task}"])
                  for rig in ("fixed_six", "random_mean") for task in ("vehicle", "lane")]
        print(f"{run:12} {values[0]:13.2f} {values[1]:12.2f} {values[2]:16.2f} {values[3]:13.2f}")


if __name__ == "__main__":
    stage1()
    ppo()
