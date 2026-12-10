"""Cross-check the published benchmark index against the individual run logs."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
CASES = {
    "taught-reference": "taught",
    "final-eight": "mixed-eight",
    "final-random-a": "random-20261209",
    "final-random-b": "random-20261210",
    "final-tray": "moving-tray",
    "final-clearance": "jaw-clearance",
}


def check(label, expected, observed):
    if observed != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {observed!r}")


def verify_online(label, directory, expected):
    path = ROOT / "online" / directory / "results.json"
    report = json.loads(path.read_text())
    trial, = report["trials"]
    captures = trial["observations"]
    observations = {obs["observation_id"] for obs in captures}
    duration = round(captures[-1]["capture_sim_s"] - captures[0]["capture_sim_s"], 2)
    actual = {
        "scene": trial["scene"], "sim_s": duration, "passed": trial["passed"],
        "correct": len(trial["referee_correct_bins"]), "expected": len(trial["referee_expected"]),
        "observations": len(captures),
    }
    check(label, {key: expected[key] for key in actual}, actual)
    check(f"{label} attempt count", len(expected["actions"]), len(trial["actions"]))
    check(f"{label} seed", int(directory.split("-")[-1]) if directory.startswith("random-") else 20261209,
          report["random_seed"])
    for action, indexed in zip(trial["actions"], expected["actions"]):
        check(f"{label} observation", True, action["observation_id"] in observations)
        check(f"{label} attempt",
              (indexed["item"], indexed["class_bin"], indexed["success"], indexed["failures"], indexed["arrival"]),
              (action["prediction"], action["destination"], action["verified_success"],
               action["failure_reasons"], action["actual_arrivals"]))


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    check("online index", set(CASES), set(summary["online"]))
    for label, directory in CASES.items():
        verify_online(label, directory, summary["online"][label])
    for label, directory in (("taught", "taught"), ("direct_checked", "shortcut")):
        entry = summary["parallel"][label]
        raw = json.loads((ROOT / "parallel" / directory / "verification.json").read_text())
        check(label, (entry["sim_s"], entry["success"], entry["parallel_motion_s"],
                      entry["unexpected_robot_contacts_500Hz"], entry["unexpected_carried_payload_contacts_500Hz"]),
              (raw["duration_s"], len(raw["passed"]), raw["overlap_s"],
               raw["unexpected_contacts_500hz"], raw["payload_contacts_500hz"]))
    print("Evidence index matches six online runs and two parallel fixtures.")


if __name__ == "__main__":
    main()
