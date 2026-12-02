"""Share of tested factors each explanation names.

    uv run python scripts/factor_coverage.py configs/experiment_qwen.yaml \
        results/explanations results/explanations_ablation \
        results/explanations_reasoning results/ask_why

A tested factor is a B3 value or a B4 tool with a verdict (CAUSAL or NOT CAUSAL) in the
evidence. An explanation "names" a factor if the factor's text appears in it, ignoring case.
Each folder must hold explanation files with the usual `<task>-<model>-<setup>.jsonl` names;
with no folders given, the config's explanations_dir and ask_why results_dir are used.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from dialexp.config import load_config


def _rows(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}


def tested_factors(evidence: dict) -> list[str]:
    b3, b4 = evidence.get("b3") or {}, evidence.get("b4") or {}
    values = [str(f.get("value")) for f in b3.get("causal_factors", []) + b3.get("non_causal_factors", [])]
    tools = [t["tool"] for t in b4.get("causal_tools", []) + b4.get("non_causal_tools", [])]
    return [x.lower() for x in values + tools if x and x != "None"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("dirs", nargs="*", help="folders of explanation files to compare")
    args = parser.parse_args()

    config = load_config(args.config)
    model = config.model.split("/")[-1]
    dirs = args.dirs or [config.step_c["explanations_dir"], config.ask_why["results_dir"]]

    print(f"{'folder':32s} {'examples':>8s} {'mean named':>10s} {'all named':>9s}")
    for folder in dirs:
        shares = []
        for task in config.tasks:
            for setup in config.setups:
                name = f"{task}-{model}-{setup}.jsonl"
                evidence = _rows(Path(config.step_c["evidence_dir"]) / name)
                explanations = _rows(Path(folder) / name)
                for row_id, row in evidence.items():
                    factors = tested_factors(row["evidence"])
                    if not factors or row_id not in explanations:
                        continue
                    text = (explanations[row_id].get("explanation") or "").lower()
                    shares.append(sum(f in text for f in factors) / len(factors))
        if shares:
            print(f"{folder:32s} {len(shares):8d} {mean(shares):10.0%} {sum(s == 1 for s in shares):9d}")
        else:
            print(f"{folder:32s} no matching explanations")


if __name__ == "__main__":
    main()
