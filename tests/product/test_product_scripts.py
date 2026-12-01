"""Static checks of the Windows launch scripts (they cannot run on Linux CI)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted((ROOT / "scripts").glob("*.bat"))


def test_scripts_exist():
    assert {p.name for p in SCRIPTS} == {"setup_windows.bat", "run_demo.bat", "run_api.bat"}


def test_scripts_never_touch_frozen_artifacts():
    for path in SCRIPTS:
        text = path.read_text(encoding="ascii")  # plain ASCII: safe for cmd.exe code pages
        assert "--overwrite" not in text, path
        assert "evaluate_final" not in text, path
        assert "--output-dir models\\demo" in text or "src.train" not in text, path


def test_run_demo_needs_no_network_and_checks_environment():
    text = (ROOT / "scripts" / "run_demo.bat").read_text(encoding="ascii")
    assert "pip install" not in text and "src.train" not in text
    assert "import streamlit, sklearn, yaml, fastapi, pydantic" in text


def test_scripts_use_crlf():
    for path in SCRIPTS:
        data = path.read_bytes()
        assert data.count(b"\n") == data.count(b"\r\n"), path
