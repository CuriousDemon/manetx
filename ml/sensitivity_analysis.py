from dataclasses import replace
from pathlib import Path

from config import SimConfig
from ml.comparison import export_records
from ml.improvement_comparison import run_comparison

ATTACK_PERIODS = (10, 20, 40)
EVALUATION_SEEDS = (220, 221, 222, 223, 224)

OUTPUT_DIR = Path("data/experiments/m3")


def main():
    paths = {
        "held_out": OUTPUT_DIR / "sensitivity_held_out_220_224.csv",
        "closed_loop": OUTPUT_DIR / "sensitivity_closed_loop_220_224.csv",
    }

    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)

    all_records = {
        "held_out": [],
        "closed_loop": [],
    }

    for period in ATTACK_PERIODS:
        cfg = replace(
            SimConfig(),
            on_off_period_s=period,
        )

        print(f"\nAttack period: {period} seconds")

        for experiment in ("held_out", "closed_loop"):
            print(f"\nExperiment: {experiment}")

            records = run_comparison(
                experiment,
                EVALUATION_SEEDS,
                base_cfg=cfg,
            )

            for record in records:
                all_records[experiment].append({
                    "on_off_period_s": period,
                    **record,
                })

    for experiment, records in all_records.items():
        export_records(records, paths[experiment])


if __name__ == "__main__":
    main()