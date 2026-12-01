from __future__ import annotations

import os
from pathlib import Path
import pytest
import mlflow

# Ensure 64-bit precision in JAX for reproducible ODE integration
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"


class IsolatedMLflowURI(str):
    """String subclass representing an isolated file-based MLflow tracking URI.

    Ensures 100% backward compatibility everywhere a URI string is expected
    (e.g. `mlflow.tracking.MlflowClient(isolated_mlflow)` or `mlflow_tracking_uri=isolated_mlflow`).
    Also callable, allowing a test to dynamically switch or create subdirectories:
        custom_uri = isolated_mlflow("theoph_pub")
    """

    def __new__(cls, uri: str, base_dir: Path | str | None = None, active_subpath: str = ""):
        instance = super().__new__(cls, uri)
        instance.base_dir = Path(base_dir) if base_dir else None
        instance.active_subpath = active_subpath
        return instance

    def __call__(self, name: str) -> "IsolatedMLflowURI":
        if self.base_dir is None:
            raise RuntimeError("Cannot resolve custom MLflow subpath without base_dir")
        clean_name = str(name).strip().strip("/")
        target_dir = self.base_dir / clean_name / "uri" / "mlruns"
        target_dir.mkdir(parents=True, exist_ok=True)
        new_uri = f"file://{target_dir.resolve()}"
        mlflow.set_tracking_uri(new_uri)
        return IsolatedMLflowURI(new_uri, base_dir=self.base_dir, active_subpath=clean_name)


@pytest.fixture(autouse=True)
def isolated_mlflow(request, tmp_path):
    """Isolate MLflow runs to a structured temporary directory for test reproducibility.

    Prevents ANY test runs from polluting the shared development Postgres database
    or production MLflow tracking server (e.g. http://mlflow-server:5000).

    Supports:
    1. Marker: `@pytest.mark.mlflow_name("theoph_pub")`
    2. Indirect parameterization: `@pytest.mark.parametrize("isolated_mlflow", ["theoph_pub"], indirect=True)`
    3. Inferred regression test grouping:
       - theoph publication -> 'theoph_pub'
       - theoph default -> 'theoph_default'
       - nimo publication -> 'nimo_pub'
       - nimo default -> 'nimo_default'
       - predict tests -> 'predict_tests'
       - eval tests -> 'eval_tests'
       - data prep tests -> 'data_prep_tests'
    4. Explicit call inside test: `isolated_mlflow("custom_name")`
    """
    prev_tracking_uri = mlflow.get_tracking_uri()

    marker = request.node.get_closest_marker("mlflow_name")
    marker_name = str(marker.args[0]) if marker and marker.args else None

    # Regression tests marked with regression_tests_XXX log directly to the central MLflow server
    # so they appear under clean, permanent experiments in http://localhost:5001.
    if marker_name and marker_name.startswith("regression_tests_"):
        server_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
        mlflow.set_tracking_uri(server_uri)
        uri_obj = IsolatedMLflowURI(server_uri, base_dir=tmp_path, active_subpath=marker_name)
        try:
            yield uri_obj
        finally:
            mlflow.set_tracking_uri(prev_tracking_uri)
        return

    # All other tests (unit, data-prep, eval) are isolated to a temporary directory
    if marker_name:
        sub_name = marker_name
    elif hasattr(request, "param") and request.param:
        sub_name = str(request.param)
    else:
        test_name = request.node.name
        if "predict" in test_name:
            sub_name = "predict_tests"
        elif "eval" in test_name:
            sub_name = "eval_tests"
        elif "data_prep" in test_name or "unpack" in test_name or "pop_coeff" in test_name:
            sub_name = "data_prep_tests"
        else:
            sub_name = test_name.removeprefix("test_")

    target_dir = tmp_path / sub_name / "uri" / "mlruns"
    target_dir.mkdir(parents=True, exist_ok=True)
    temp_tracking_uri = f"file://{target_dir.resolve()}"
    mlflow.set_tracking_uri(temp_tracking_uri)

    uri_obj = IsolatedMLflowURI(temp_tracking_uri, base_dir=tmp_path, active_subpath=sub_name)
    try:
        yield uri_obj
    finally:
        mlflow.set_tracking_uri(prev_tracking_uri)
