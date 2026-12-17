"""Smoke tests verifying project structure, imports, and core stack readiness."""

import ast
import importlib
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "package_name",
    [
        "src",
        "src.analytics",
        "src.data",
        "src.models",
        "src.optimization",
        "src.simulation",
        "src.utils",
    ],
)
def test_project_packages_importable(package_name: str) -> None:
    """Verify all top-level src packages import cleanly."""
    module = importlib.import_module(package_name)
    assert module is not None


@pytest.mark.parametrize(
    "dependency",
    [
        "streamlit",
        "fastapi",
        "sqlalchemy",
        "alembic",
        "pydantic_settings",
        "pandas",
        "numpy",
        "sklearn",
        "xgboost",
        "plotly",
        "ortools.linear_solver.pywraplp",
    ],
)
def test_core_dependencies_importable(dependency: str) -> None:
    """Verify required SupplyChainIQ stack libraries import without errors."""
    module = importlib.import_module(dependency)
    assert module is not None


def test_ortools_solver_sanity() -> None:
    """Verify OR-Tools linear solver solves a minimal optimization problem."""
    from ortools.linear_solver import pywraplp

    solver = pywraplp.Solver.CreateSolver("GLOP")
    assert solver is not None

    x = solver.NumVar(0.0, 10.0, "x")
    solver.Maximize(2.0 * x)
    status = solver.Solve()

    assert status == pywraplp.Solver.OPTIMAL
    assert pytest.approx(x.solution_value(), rel=1e-6) == 10.0


def test_sqlalchemy_sqlite_in_memory_sanity() -> None:
    """Verify SQLAlchemy 2.x executes a basic query against SQLite."""
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar_one()
    assert result == 1


def test_home_app_preserved_and_valid_python() -> None:
    """Verify app/Home.py exists and parses cleanly without syntax errors."""
    home_path = PROJECT_ROOT / "app" / "Home.py"
    assert home_path.is_file()
    source = home_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert tree is not None
    assert "SupplyChainIQ" in source
