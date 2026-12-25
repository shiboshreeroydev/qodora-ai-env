"""Run: python3 tests/test_env.py"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    return subprocess.run(args, capture_output=True, text=True, cwd=ROOT)


def test_scripts_syntax():
    for s in ["install.sh", "ai", "scripts/doctor.sh", "scripts/update.sh"]:
        r = run("bash", "-n", s)
        assert r.returncode == 0, (s, r.stderr)


def test_install_dry_run():
    r = run("bash", "install.sh", "--dry-run", "--minimal")
    assert r.returncode == 0 and "DRY-RUN" in r.stdout


def test_ai_help_and_validate():
    r = run("bash", "ai", "help")
    assert "ai doctor" in r.stdout and "ai train" in r.stdout
    r = run(sys.executable, "templates/make_dataset.py", "examples/sample_dataset.jsonl")
    assert r.returncode == 0 and "4 rows" in r.stdout


def test_templates_compile():
    for f in ROOT.glob("templates/*.py"):
        compile(f.read_text(encoding="utf-8"), str(f), "exec")
    compile((ROOT / "tools/pdf_book_dataset.py").read_text(encoding="utf-8"), "pdf", "exec")


def test_sample_dataset_format():
    for line in (ROOT / "examples/sample_dataset.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        assert r["messages"][-1]["role"] == "assistant"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL TESTS PASS")
