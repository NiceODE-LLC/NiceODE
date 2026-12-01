"""SQLite baseline database module for regression test cases.

Provides an append-only store for regression baselines across library versions,
git commits, and compiler configurations, enabling trend tracking and automated
retrieval of the latest baseline for regression testing.

Usage:
    poetry run python tests/regression/tools/baseline_db.py --seed
    poetry run python tests/regression/tools/baseline_db.py --trends
    poetry run python tests/regression/tools/baseline_db.py --trends theoph_safe_default
    poetry run python tests/regression/tools/baseline_db.py --show-config 18
"""

from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import inspect
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_DIR = Path(__file__).resolve().parents[1] / "baselines"
DB_PATH = BASELINE_DIR / "regression_baselines.sqlite"


def get_git_info() -> Tuple[str, str]:
    """Retrieve current git commit SHA and branch name."""
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        return commit, branch
    except Exception:
        return "unknown", "unknown"


def get_db_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open or create a SQLite database connection with row factory enabled."""
    target_path = Path(db_path) if db_path is not None else DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize database tables and indexes if they do not exist, and perform migrations."""
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS baselines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_name TEXT NOT NULL,
                baseline_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                git_commit TEXT,
                git_branch TEXT,
                description TEXT,
                objective REAL,
                neg2ll REAL,
                diff_neg2ll_objf REAL,
                speedup_flags TEXT,
                nit INTEGER,
                opt_time_s REAL,
                total_time_s REAL,
                config_json TEXT,
                params_json TEXT,
                payload_json TEXT NOT NULL
            );
            """
        )

        # Schema migrations for existing databases
        cursor.execute("PRAGMA table_info(baselines);")
        existing_cols = {row["name"] for row in cursor.fetchall()}
        if "diff_neg2ll_objf" not in existing_cols:
            cursor.execute("ALTER TABLE baselines ADD COLUMN diff_neg2ll_objf REAL;")
        if "speedup_flags" not in existing_cols:
            cursor.execute("ALTER TABLE baselines ADD COLUMN speedup_flags TEXT;")
        if "config_json" not in existing_cols:
            cursor.execute("ALTER TABLE baselines ADD COLUMN config_json TEXT;")

        # Backfill diff_neg2ll_objf for existing rows if null
        cursor.execute(
            """
            UPDATE baselines
            SET diff_neg2ll_objf = neg2ll - objective
            WHERE diff_neg2ll_objf IS NULL AND neg2ll IS NOT NULL AND objective IS NOT NULL;
            """
        )

        # Backfill speedup_flags for existing rows if null, ensuring initial non-pub defaults are None
        cursor.execute(
            """
            UPDATE baselines
            SET speedup_flags = CASE
                WHEN id IN (2, 4, 6, 8, 10, 12) OR description LIKE '%Seeded%default%' THEN NULL
                WHEN case_name LIKE '%default%' THEN '[fast: omega2+Ji]'
                ELSE '[pub]'
            END
            WHERE speedup_flags IS NULL OR id IN (2, 4, 6, 8, 10, 12) OR description LIKE '%Seeded%default%';
            """
        )

        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_baselines_case_id ON baselines(case_name, id DESC);"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_baselines_case_time ON baselines(case_name, created_at DESC);"
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS test_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                test_name TEXT NOT NULL,
                case_name TEXT,
                test_ast_hash TEXT,
                created_at TEXT NOT NULL,
                git_commit TEXT,
                git_branch TEXT,
                status TEXT NOT NULL,
                objective REAL,
                neg2ll REAL,
                diff_neg2ll_objf REAL,
                nit INTEGER,
                opt_time_s REAL,
                total_time_s REAL,
                speedup_flags TEXT,
                config_json TEXT,
                params_json TEXT,
                error_message TEXT,
                mlflow_run_id TEXT,
                mlflow_experiment_name TEXT
            );
            """
        )
        cursor.execute("PRAGMA table_info(test_runs);")
        existing_test_cols = {row["name"] for row in cursor.fetchall()}
        if "mlflow_run_id" not in existing_test_cols:
            cursor.execute("ALTER TABLE test_runs ADD COLUMN mlflow_run_id TEXT;")
        if "mlflow_experiment_name" not in existing_test_cols:
            cursor.execute("ALTER TABLE test_runs ADD COLUMN mlflow_experiment_name TEXT;")

        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_test_runs_test_time ON test_runs(test_name, created_at DESC);"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_test_runs_status ON test_runs(status);"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_test_runs_mlflow ON test_runs(mlflow_run_id);"
        )
        conn.commit()


def derive_speedup_flags(
    config: Optional[Dict[str, Any]],
    case_name: str,
    description: Optional[str] = None,
) -> Optional[str]:
    """Derive compact human-readable speedup tags based on configuration or case name."""
    if config is not None:
        pub_mode = config.get("publication_mode", False)
        if pub_mode:
            return "[pub]"
        omega_reuse = config.get("reuse_omega_inversion", False)
        sens_reuse = config.get("reuse_inner_sensitivities", False)
        if not omega_reuse and not sens_reuse:
            return None
        tags = []
        if omega_reuse:
            tags.append("omega2")
        if sens_reuse:
            tags.append("Ji")
        tols = config.get("tolerances", {})
        xtol = tols.get("optimizer_outer_xtol")
        if xtol is not None and xtol > 1e-6:
            tags.append("xtol")
        return f"[fast: {'+'.join(tags)}]"

    if "default" not in case_name:
        return "[pub]"
    if description and "seeded" in description.lower():
        return None
    return "[fast: omega2+Ji]"


def record_baseline(
    case_name: str,
    payload: Dict[str, Any],
    baseline_type: Optional[str] = None,
    description: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    speedup_flags: Optional[str] = None,
    opt_time_s: Optional[float] = None,
    total_time_s: Optional[float] = None,
    git_commit: Optional[str] = None,
    git_branch: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Record a new baseline entry in the database.

    Parameters
    ----------
    case_name : str
        The unique test case identifier (e.g. 'theoph_safe', 'theoph_safe_default', 'theoph_safe_post_fit').
    payload : dict
        Full baseline JSON dictionary used for bitwise assertions.
    baseline_type : str, optional
        'fit' or 'post_fit'. Inferred from case_name or payload if None.
    description : str, optional
        Human-readable description / notes for this baseline run.
    config : dict, optional
        Serialized CompartmentalModel parameterization (tolerances, solver, optimizer, flags).
    speedup_flags : str, optional
        Speedup tag e.g. '[pub]' or '[fast: omega2+Ji]'. Inferred if None.
    opt_time_s : float, optional
        Wall-clock time spent in pure optimizer execution.
    total_time_s : float, optional
        Total runtime in seconds (including compilation and diagnostics).
    git_commit : str, optional
        Git commit SHA. Auto-detected if None.
    git_branch : str, optional
        Git branch name. Auto-detected if None.
    db_path : Path, optional
        Custom database path. Defaults to DB_PATH.

    Returns
    -------
    int
        The auto-incremented record ID of the inserted baseline.
    """
    init_db(db_path)
    if git_commit is None or git_branch is None:
        auto_commit, auto_branch = get_git_info()
        git_commit = git_commit or auto_commit
        git_branch = git_branch or auto_branch

    # Infer baseline_type
    if baseline_type is None:
        baseline_type = "post_fit" if "post_fit" in case_name else "fit"

    if speedup_flags is None:
        speedup_flags = derive_speedup_flags(config, case_name, description)

    # Extract summary metrics from payload
    objective: Optional[float] = None
    neg2ll: Optional[float] = None
    nit: Optional[int] = None
    params_summary: Dict[str, Any] = {}

    if baseline_type == "post_fit":
        objective = float(payload.get("fun")) if payload.get("fun") is not None else None
        neg2ll = float(payload.get("neg2ll")) if payload.get("neg2ll") is not None else None
        nit = int(payload.get("nit")) if payload.get("nit") is not None else None
        if "param_summary" in payload and isinstance(payload["param_summary"], dict):
            # Extract fitted values from DataFrame split format
            ps = payload["param_summary"]
            if "columns" in ps and "data" in ps and "fitted_param_val" in ps["columns"]:
                val_col_idx = ps["columns"].index("fitted_param_val")
                name_col_idx = (
                    ps["columns"].index("model_coeff")
                    if "model_coeff" in ps["columns"]
                    else (
                        ps["columns"].index("fit_result_summary_name")
                        if "fit_result_summary_name" in ps["columns"]
                        else None
                    )
                )
                if name_col_idx is not None:
                    for row in ps["data"]:
                        param_name = str(row[name_col_idx])
                        param_val = row[val_col_idx]
                        if param_val is not None:
                            params_summary[param_name] = float(param_val)
    else:
        final_block = payload.get("final", {})
        if "objective" in final_block and final_block["objective"] is not None:
            objective = float(final_block["objective"])
        if "neg2_loglikelihood" in final_block and final_block["neg2_loglikelihood"] is not None:
            neg2ll = float(final_block["neg2_loglikelihood"])
        if "nit" in final_block and final_block["nit"] is not None:
            nit = int(final_block["nit"])

        if "final_params" in payload and isinstance(payload["final_params"], dict):
            params_summary = {
                k: float(v)
                for k, v in payload["final_params"].items()
                if v is not None
            }

        if total_time_s is None and "source" in payload and isinstance(payload["source"], dict):
            total_time_s = payload["source"].get("duration_s")

    diff_neg2ll_objf = (
        (neg2ll - objective) if (neg2ll is not None and objective is not None) else None
    )

    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO baselines (
                case_name, baseline_type, created_at, git_commit, git_branch,
                description, objective, neg2ll, diff_neg2ll_objf, speedup_flags,
                nit, opt_time_s, total_time_s, config_json, params_json, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                case_name,
                baseline_type,
                now_utc,
                git_commit,
                git_branch,
                description or "Baseline recording",
                objective,
                neg2ll,
                diff_neg2ll_objf,
                speedup_flags,
                nit,
                opt_time_s,
                total_time_s,
                json.dumps(config) if config else None,
                json.dumps(params_summary) if params_summary else None,
                json.dumps(payload),
            ),
        )
        conn.commit()
        return cursor.lastrowid


def compute_test_ast_hash(func_or_code: Union[Callable, str, None]) -> Optional[str]:
    """Compute an 8-character SHA256 hash of the normalized Python AST of a function or code string.

    Ignores comments, docstrings, formatting, and whitespace to ensure
    the hash strictly reflects executable AST logic.
    """
    if func_or_code is None:
        return None
    try:
        if callable(func_or_code):
            src = inspect.getsource(func_or_code)
        else:
            src = str(func_or_code)
        parsed = ast.parse(src)
        dumped = ast.dump(parsed, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:8]
    except Exception:
        return None


def record_test_run(
    test_name: str,
    status: str,
    case_name: Optional[str] = None,
    test_ast_hash: Optional[str] = None,
    objective: Optional[float] = None,
    neg2ll: Optional[float] = None,
    diff_neg2ll_objf: Optional[float] = None,
    nit: Optional[int] = None,
    opt_time_s: Optional[float] = None,
    total_time_s: Optional[float] = None,
    speedup_flags: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    params_summary: Optional[Dict[str, float]] = None,
    error_message: Optional[str] = None,
    mlflow_run_id: Optional[str] = None,
    mlflow_experiment_name: Optional[str] = None,
    mlflow_tracking_uri: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Record a test execution result and telemetry into the test_runs table.

    Parameters
    ----------
    test_name : str
        Name of the test function (e.g. 'test_nimo_unregularized_publication').
    status : str
        Outcome status ('PASSED' or 'FAILED').
    case_name : str, optional
        Associated baseline case name (e.g. 'nimo_noreg').
    test_ast_hash : str, optional
        8-char hash of the test's normalized AST.
    objective : float, optional
        Final optimization objective value.
    neg2ll : float, optional
        Final -2 log-likelihood.
    diff_neg2ll_objf : float, optional
        Analytical neg2ll - OBJF difference.
    nit : int, optional
        Number of iterations.
    opt_time_s : float, optional
        Pure optimization runtime in seconds.
    total_time_s : float, optional
        Total test duration in seconds.
    speedup_flags : str, optional
        Speedup tags (e.g. '[pub]', '[fast: omega2+Ji]').
    config : dict, optional
        Model configuration dictionary.
    params_summary : dict, optional
        Fitted parameters dictionary.
    error_message : str, optional
        Failure error message or assertion trace if failed.
    mlflow_run_id : str, optional
        Associated MLflow Run ID for cross-referencing.
    mlflow_experiment_name : str, optional
        Associated MLflow Experiment name.
    mlflow_tracking_uri : str, optional
        Custom MLflow tracking URI for setting cross-referencing tags.
    db_path : Path, optional
        Custom SQLite database path.

    Returns
    -------
    int
        The row ID of the newly inserted test run record.
    """
    init_db(db_path)
    git_commit, git_branch = get_git_info()
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if diff_neg2ll_objf is None and neg2ll is not None and objective is not None:
        diff_neg2ll_objf = float(neg2ll) - float(objective)

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO test_runs (
                test_name, case_name, test_ast_hash, created_at, git_commit, git_branch,
                status, objective, neg2ll, diff_neg2ll_objf, nit, opt_time_s, total_time_s,
                speedup_flags, config_json, params_json, error_message, mlflow_run_id, mlflow_experiment_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                test_name,
                case_name,
                test_ast_hash,
                now_utc,
                git_commit,
                git_branch,
                status,
                objective,
                neg2ll,
                diff_neg2ll_objf,
                nit,
                opt_time_s,
                total_time_s,
                speedup_flags,
                json.dumps(config) if config else None,
                json.dumps(params_summary) if params_summary else None,
                error_message,
                mlflow_run_id,
                mlflow_experiment_name,
            ),
        )
        conn.commit()
        test_run_id = cursor.lastrowid

        # Bidirectional cross-referencing: Tag the MLflow run with SQLite telemetry identifiers
        if mlflow_run_id:
            try:
                import mlflow
                target_uri = mlflow_tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
                client = mlflow.tracking.MlflowClient(tracking_uri=target_uri)
                client.set_tag(mlflow_run_id, "sqlite_test_run_id", str(test_run_id))
                client.set_tag(mlflow_run_id, "test_name", str(test_name))
                if test_ast_hash:
                    client.set_tag(mlflow_run_id, "test_ast_hash", str(test_ast_hash))
                if case_name:
                    client.set_tag(mlflow_run_id, "case_name", str(case_name))
            except Exception:
                pass

        return test_run_id


def get_test_runs(
    n_runs: int = 20,
    case_name: Optional[str] = None,
    test_name: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve recent test execution records from test_runs table."""
    target_path = Path(db_path) if db_path is not None else DB_PATH
    if not target_path.exists():
        return []

    init_db(target_path)
    with get_db_connection(target_path) as conn:
        cursor = conn.cursor()
        query = "SELECT * FROM test_runs"
        params: List[Any] = []
        conditions: List[str] = []

        if case_name is not None:
            conditions.append("case_name = ?")
            params.append(case_name)
        if test_name is not None:
            conditions.append("test_name = ?")
            params.append(test_name)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY id DESC LIMIT ?;"
        params.append(n_runs)

        cursor.execute(query, tuple(params))
        return [dict(row) for row in cursor.fetchall()]


def show_test_runs(
    n_runs: int = 20,
    case_name: Optional[str] = None,
    test_name: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Format recent test run telemetry into a clean CLI table."""
    runs = get_test_runs(n_runs=n_runs, case_name=case_name, test_name=test_name, db_path=db_path)
    if not runs:
        return "No test run records found in database."

    sep_width = 165
    lines = []
    lines.append("=" * sep_width)
    lines.append(f"{'RECENT TEST RUN EXECUTION TELEMETRY':^{sep_width}}")
    lines.append("=" * sep_width)

    header = (
        f"{'ID':>4} | {'Created (UTC)':<19} | {'Commit':<8} | {'AST Hash':<8} | "
        f"{'Test Name':<34} | {'Status':<6} | {'Objective':>11} | {'neg2ll':>11} | "
        f"{'nit':>3} | {'Opt Time':>8} | {'Tot Time':>8} | {'MLflow ID':<10} | {'Flags':<12}"
    )
    lines.append(header)
    lines.append("-" * sep_width)

    for r in runs:
        dt_str = r["created_at"][:19].replace("T", " ")
        commit = r["git_commit"] or "unknown"
        ast_hash = r["test_ast_hash"] or "unknown"
        tname = (r["test_name"] or "")[:34]
        status = r["status"]
        obj_str = f"{r['objective']:.4f}" if r["objective"] is not None else "N/A"
        neg_str = f"{r['neg2ll']:.4f}" if r["neg2ll"] is not None else "N/A"
        nit_str = str(r["nit"]) if r["nit"] is not None else "N/A"
        opt_str = f"{r['opt_time_s']:.2f}s" if r["opt_time_s"] is not None else "N/A"
        tot_str = f"{r['total_time_s']:.1f}s" if r["total_time_s"] is not None else "N/A"
        mlflow_id = (r.get("mlflow_run_id") or "-")[:8]
        flags = (r["speedup_flags"] or "-")[:12]

        lines.append(
            f"{r['id']:>4} | {dt_str:<19} | {commit:<8} | {ast_hash:<8} | "
            f"{tname:<34} | {status:<6} | {obj_str:>11} | {neg_str:>11} | "
            f"{nit_str:>3} | {opt_str:>8} | {tot_str:>8} | {mlflow_id:<10} | {flags:<12}"
        )
        if r["error_message"]:
            first_err_line = r["error_message"].strip().split("\n")[0][:140]
            lines.append(f"     └─ Error: {first_err_line}")

    lines.append("=" * sep_width)
    return "\n".join(lines)


def get_latest_baseline(
    case_name: str,
    git_commit: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Retrieve the latest baseline payload for a given case_name.

    Parameters
    ----------
    case_name : str
        The case name identifier (e.g. 'theoph_safe', 'theoph_safe_post_fit').
    git_commit : str, optional
        Filter by specific git commit SHA if provided.
    db_path : Path, optional
        Custom database path. Defaults to DB_PATH.

    Returns
    -------
    dict or None
        The parsed payload dictionary, or None if no matching baseline exists.
    """
    target_path = Path(db_path) if db_path is not None else DB_PATH
    if not target_path.exists():
        return None

    init_db(target_path)
    with get_db_connection(target_path) as conn:
        cursor = conn.cursor()
        if git_commit is not None:
            cursor.execute(
                """
                SELECT payload_json FROM baselines
                WHERE case_name = ? AND git_commit LIKE ?
                ORDER BY id DESC LIMIT 1;
                """,
                (case_name, f"{git_commit}%"),
            )
        else:
            cursor.execute(
                """
                SELECT payload_json FROM baselines
                WHERE case_name = ?
                ORDER BY id DESC LIMIT 1;
                """,
                (case_name,),
            )
        row = cursor.fetchone()
        if row is not None:
            return json.loads(row["payload_json"])
    return None


def get_first_baseline(
    case_name: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Retrieve the earliest (initial seeded) baseline payload for a given case_name.

    Parameters
    ----------
    case_name : str
        The case name identifier (e.g. 'nimo_noreg', 'theoph_safe').
    db_path : Path, optional
        Custom database path. Defaults to DB_PATH.

    Returns
    -------
    dict or None
        The parsed payload dictionary of the earliest record, or None if not found.
    """
    target_path = Path(db_path) if db_path is not None else DB_PATH
    if not target_path.exists():
        return None

    init_db(target_path)
    with get_db_connection(target_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT payload_json FROM baselines
            WHERE case_name = ?
            ORDER BY id ASC LIMIT 1;
            """,
            (case_name,),
        )
        row = cursor.fetchone()
        if row is not None:
            return json.loads(row["payload_json"])
    return None


def get_baseline_history(
    case_name: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve all recorded baselines, optionally filtered by case_name."""
    target_path = Path(db_path) if db_path is not None else DB_PATH
    if not target_path.exists():
        return []

    init_db(target_path)
    with get_db_connection(target_path) as conn:
        cursor = conn.cursor()
        if case_name is not None:
            cursor.execute(
                """
                SELECT id, case_name, baseline_type, created_at, git_commit, git_branch,
                       description, objective, neg2ll, diff_neg2ll_objf, speedup_flags,
                       nit, opt_time_s, total_time_s, config_json, params_json
                FROM baselines
                WHERE case_name = ?
                ORDER BY id ASC;
                """,
                (case_name,),
            )
        else:
            cursor.execute(
                """
                SELECT id, case_name, baseline_type, created_at, git_commit, git_branch,
                       description, objective, neg2ll, diff_neg2ll_objf, speedup_flags,
                       nit, opt_time_s, total_time_s, config_json, params_json
                FROM baselines
                ORDER BY case_name ASC, id ASC;
                """
            )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_baseline_config(record_id: int, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve the full model configuration JSON for a specific baseline record ID."""
    target_path = Path(db_path) if db_path is not None else DB_PATH
    if not target_path.exists():
        return None

    init_db(target_path)
    with get_db_connection(target_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT config_json, case_name, created_at FROM baselines WHERE id = ?;", (record_id,))
        row = cursor.fetchone()
        if row is not None and row["config_json"] is not None:
            return json.loads(row["config_json"])
    return None


def seed_from_existing_json(
    baseline_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    force: bool = False,
) -> int:
    """Seed the database with all existing JSON baseline files.

    Parameters
    ----------
    baseline_dir : Path, optional
        Directory containing JSON baselines. Defaults to BASELINE_DIR.
    db_path : Path, optional
        Database destination path. Defaults to DB_PATH.
    force : bool, default False
        If True, re-inserts JSON files even if records already exist.

    Returns
    -------
    int
        Number of seeded baseline records.
    """
    b_dir = Path(baseline_dir) if baseline_dir is not None else BASELINE_DIR
    init_db(db_path)

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM baselines;")
        count = cursor.fetchone()[0]
        if count > 0 and not force:
            print(f"[Baseline DB] Database already contains {count} records. Use force=True to re-seed.")
            return 0

    json_files = sorted(b_dir.glob("*.json"))
    inserted = 0

    for p in json_files:
        case_name = p.stem
        try:
            with open(p, "r") as f:
                payload = json.load(f)
        except Exception as e:
            print(f"[Baseline DB] Skipping {p.name}: failed to load JSON ({e})")
            continue

        is_default = "default" in case_name
        desc = (
            "Modern default baseline (no speedups)"
            if is_default
            else "Historical publication baseline"
        )
        flags = None if is_default else "[pub]"

        record_id = record_baseline(
            case_name=case_name,
            payload=payload,
            description=desc,
            speedup_flags=flags,
            db_path=db_path,
        )
        print(f"[Baseline DB] Seeded record #{record_id:03d}: {case_name}")
        inserted += 1

    print(f"[Baseline DB] Successfully seeded {inserted} baselines into {DB_PATH.name}.")
    return inserted


def show_baseline_trends(
    case_name: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Generate a formatted trend comparison of recorded baselines.

    Parameters
    ----------
    case_name : str, optional
        If provided, limits report to this test case. Otherwise shows all cases.
    db_path : Path, optional
        Database path.

    Returns
    -------
    str
        Formatted text table report.
    """
    history = get_baseline_history(case_name=case_name, db_path=db_path)
    if not history:
        return "No baseline records found in database."

    # Group by case_name
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for entry in history:
        grouped.setdefault(entry["case_name"], []).append(entry)

    sep_width = 148
    lines: List[str] = []
    lines.append("=" * sep_width)
    lines.append(f"{'BASELINE TREND REPORT':^{sep_width}}")
    lines.append("=" * sep_width)

    for cname, entries in grouped.items():
        lines.append(f"\nCase: {cname} ({len(entries)} versions recorded)")
        lines.append("-" * sep_width)
        header = (
            f"{'ID':>4} | {'Created (UTC)':<19} | {'Commit':<8} | "
            f"{'Objective':>13} | {'neg2ll':>13} | {'neg2ll-OBJF':>12} | "
            f"{'nit':>4} | {'Opt Time':>9} | {'Total Time':>10} | {'Flags':<18} | {'Description'}"
        )
        lines.append(header)
        lines.append("-" * sep_width)

        first_obj = entries[0]["objective"]
        first_neg = entries[0]["neg2ll"]
        first_diff = entries[0]["diff_neg2ll_objf"]
        first_opt = entries[0]["opt_time_s"]
        first_tot = entries[0]["total_time_s"]

        for row in entries:
            dt_str = row["created_at"][:19].replace("T", " ")
            commit = row["git_commit"] or "unknown"
            obj_str = f"{row['objective']:.6f}" if row["objective"] is not None else "N/A"
            neg_str = f"{row['neg2ll']:.6f}" if row["neg2ll"] is not None else "N/A"
            diff_str = (
                f"{row['diff_neg2ll_objf']:+.4f}"
                if row["diff_neg2ll_objf"] is not None
                else "N/A"
            )
            nit_str = str(row["nit"]) if row["nit"] is not None else "N/A"
            opt_str = f"{row['opt_time_s']:.2f}s" if row["opt_time_s"] is not None else "N/A"
            tot_str = f"{row['total_time_s']:.1f}s" if row["total_time_s"] is not None else "N/A"
            flags_str = (row["speedup_flags"] or "-")[:18]
            desc = row["description"] or ""
            lines.append(
                f"{row['id']:>4} | {dt_str:<19} | {commit:<8} | "
                f"{obj_str:>13} | {neg_str:>13} | {diff_str:>12} | "
                f"{nit_str:>4} | {opt_str:>9} | {tot_str:>10} | {flags_str:<18} | {desc}"
            )

        if len(entries) > 1 and first_obj is not None:
            latest = entries[-1]
            latest_opt = latest["opt_time_s"]
            latest_tot = latest["total_time_s"]
            if latest["objective"] is not None:
                d_obj = latest["objective"] - first_obj
                pct_obj = (d_obj / abs(first_obj)) * 100.0 if first_obj != 0 else 0.0
                d_neg = (
                    (latest["neg2ll"] - first_neg)
                    if (latest["neg2ll"] is not None and first_neg is not None)
                    else 0.0
                )
                d_diff = (
                    (latest["diff_neg2ll_objf"] - first_diff)
                    if (latest["diff_neg2ll_objf"] is not None and first_diff is not None)
                    else 0.0
                )
                time_parts = []
                if first_opt is not None and latest_opt is not None:
                    d_opt = latest_opt - first_opt
                    pct_opt = (d_opt / first_opt) * 100.0 if first_opt > 0 else 0.0
                    time_parts.append(f"Opt Time {d_opt:+.2f}s ({pct_opt:+.1f}%)")
                if first_tot is not None and latest_tot is not None:
                    d_tot = latest_tot - first_tot
                    pct_tot = (d_tot / first_tot) * 100.0 if first_tot > 0 else 0.0
                    time_parts.append(f"Tot Time {d_tot:+.1f}s ({pct_tot:+.1f}%)")

                time_str = f" | {' | '.join(time_parts)}" if time_parts else ""
                lines.append(
                    f"  Delta (Latest vs First): "
                    f"OBJF {d_obj:+.6f} ({pct_obj:+.4f}%) | "
                    f"neg2ll {d_neg:+.6f} | "
                    f"(neg2ll-OBJF) {d_diff:+.6f}"
                    f"{time_str}"
                )

    lines.append("\n" + "=" * sep_width)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage regression baseline SQLite database.")
    parser.add_argument("--seed", action="store_true", help="Seed DB from existing JSON files.")
    parser.add_argument("--force-seed", action="store_true", help="Force re-seed DB even if populated.")
    parser.add_argument("--trends", nargs="?", const="all", help="Display baseline trends (optional case_name).")
    parser.add_argument("--test-runs", nargs="?", const=20, type=int, help="Display recent test execution runs (default: 20).")
    parser.add_argument("--show-config", type=int, help="Display full JSON configuration for a baseline ID.")
    parser.add_argument("--export-json", action="store_true", help="Export latest DB records to JSON files.")

    args = parser.parse_args()

    if args.seed or args.force_seed:
        seed_from_existing_json(force=args.force_seed)

    if args.trends:
        case = None if args.trends == "all" else args.trends
        print(show_baseline_trends(case_name=case))

    if args.test_runs is not None:
        print(show_test_runs(n_runs=args.test_runs))

    if args.show_config:
        cfg = get_baseline_config(args.show_config)
        if cfg:
            print(json.dumps(cfg, indent=2))
        else:
            print(f"No configuration found for baseline record #{args.show_config}.")

    if args.export_json:
        init_db()
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT case_name FROM baselines;")
            cases = [r[0] for r in cursor.fetchall()]
        exported = 0
        for case in cases:
            payload = get_latest_baseline(case)
            if payload:
                out_path = BASELINE_DIR / f"{case}.json"
                out_path.write_text(json.dumps(payload, indent=2) + "\n")
                exported += 1
        print(f"[Baseline DB] Exported {exported} latest baselines to {BASELINE_DIR}.")

    if not any([args.seed, args.force_seed, args.trends, args.test_runs is not None, args.show_config, args.export_json]):
        parser.print_help()


if __name__ == "__main__":
    main()
