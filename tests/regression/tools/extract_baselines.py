"""Snapshot reference MLflow runs from the Postgres backend store into JSON baselines.

The regression tests in ``tests/regression`` compare fresh ``CompartmentalModel.fit2``
results against these JSON files, so the tests do not require a live Postgres connection.
Re-run this script only when you intentionally accept a new reference run
(e.g. after a deliberate numerical change), then commit the updated JSON.

Usage (from the repo root)::

    poetry run python tests/regression/tools/extract_baselines.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import psycopg2

REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_DIR = Path(__file__).resolve().parents[1] / "baselines"

DEFAULT_CASES = {
    "theoph_safe": "a953783b82984802a0d2296d3a0d7b0c",
    "theoph_unsafe": "328a58bdbba547ab98c81476832aab29",
    "nimo_noreg": "e1a732c4a18149f39cd63518d949d9ed",
    "nimo_reg": "41461eab70154eb7a32d1dd189ceebfb",
}

FINAL_PARAM_PREFIXES = ("param_", "exp_param_")


def _load_dotenv(path: Path) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def connect():
    env = {**_load_dotenv(REPO_ROOT / ".env"), **os.environ}
    return psycopg2.connect(
        host=env.get("DB_HOST", "db"),
        port=int(env.get("DB_PORT", 5432)),
        dbname=env["POSTGRES_DB"],
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
    )


def extract_run(cur, run_uuid: str) -> dict:
    cur.execute(
        """
        SELECT e.name, r.name, r.status, r.start_time, r.end_time
        FROM runs r JOIN experiments e ON e.experiment_id = r.experiment_id
        WHERE r.run_uuid = %s
        """,
        (run_uuid,),
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"Run {run_uuid} not found in the MLflow backend store.")
    exp_name, run_name, status, start_time, end_time = row

    cur.execute("SELECT key, value FROM params WHERE run_uuid = %s", (run_uuid,))
    params = dict(cur.fetchall())

    cur.execute(
        "SELECT key, value FROM latest_metrics WHERE run_uuid = %s", (run_uuid,)
    )
    latest = {k: float(v) for k, v in cur.fetchall()}

    objective_keys = [k for k in latest if k.startswith("final_surrogate_")]
    if len(objective_keys) != 1:
        raise ValueError(f"Expected one final objective metric, got {objective_keys}")
    objective_key = objective_keys[0][len("final_"):]

    cur.execute(
        """
        SELECT key, step, value FROM metrics
        WHERE run_uuid = %s AND (key LIKE 'surrogate\\_%%' OR key LIKE 'param\\_%%' OR key LIKE 'exp\\_param\\_%%')
        ORDER BY key, step, timestamp
        """,
        (run_uuid,),
    )
    trajectory: dict[str, list] = {}
    for key, step, value in cur.fetchall():
        trajectory.setdefault(key, []).append([int(step), float(value)])

    return {
        "source": {
            "run_uuid": run_uuid,
            "experiment": exp_name,
            "run_name": run_name,
            "status": status,
            "start_time_ms": start_time,
            "duration_s": (end_time - start_time) / 1000 if end_time else None,
            "loss_definition_name": params.get("loss_definition_name"),
            "loss_definition_hash": params.get("loss_definition_hash"),
            "ode_definition_hash": params.get("ode_definition_hash"),
        },
        "objective_key": objective_key,
        "final": {
            "objective": latest[f"final_{objective_key}"],
            "neg2_loglikelihood": latest["final_neg2_loglikelihood"],
            "nit": latest["final_nit"],
            "nfev": latest.get("final_nfev"),
            "success": latest["final_success"],
        },
        "final_params": {
            k: v for k, v in sorted(latest.items()) if k.startswith(FINAL_PARAM_PREFIXES)
        },
        "trajectory": trajectory,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="NAME=RUN_UUID",
        help="Override/limit to specific case(s). May be given multiple times.",
    )
    args = parser.parse_args()

    cases = dict(c.split("=", 1) for c in args.case) if args.case else DEFAULT_CASES

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    conn = connect()
    try:
        cur = conn.cursor()
        for name, run_uuid in cases.items():
            baseline = {"case": name, **extract_run(cur, run_uuid)}
            out = BASELINE_DIR / f"{name}.json"
            out.write_text(json.dumps(baseline, indent=2) + "\n")
            print(
                f"{name}: run={run_uuid} objective={baseline['final']['objective']:.10g} "
                f"nit={baseline['final']['nit']:.0f} -> {out.relative_to(REPO_ROOT)}"
            )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
