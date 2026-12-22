"""Checks that need no dataset: compile, import, --help of every script, hash of the preregistration, tables and figures from results/ (all but Fig. 3)."""
import hashlib
import importlib
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SHA256 = "eb2d2933ca5bea2c6d282ac8e15835da803f6da3121b6b8b38846fe73a4ee2e9"
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in sorted(ROOT.glob("*/*.py")):
            try:
                py_compile.compile(str(f), cfile=str(tmp / "x.pyc"), doraise=True)
                check(f"compile {f.relative_to(ROOT)}", True)
            except py_compile.PyCompileError as e:
                check(f"compile {f.relative_to(ROOT)}", False, str(e))
        for f in sorted((ROOT / "wristgap_ba").glob("[a-z]*.py")):
            try:
                importlib.import_module(f"wristgap_ba.{f.stem}")
                check(f"import wristgap_ba.{f.stem}", True)
            except Exception as e:
                check(f"import wristgap_ba.{f.stem}", False, repr(e))
        for f in sorted((ROOT / "scripts").glob("[a-z]*.py")):
            ok, out = run(f, "--help")
            check(f"--help {f.name}", ok, "" if ok else out)
        digest = hashlib.sha256((ROOT / "PREREGISTRATION_ABC.md").read_bytes()).hexdigest()
        check("sha256 PREREGISTRATION_ABC.md", digest == SHA256, digest)
        ok, out = run("scripts/make_tables.py", "--out", tmp / "tables")
        check("make_tables.py", ok, "" if ok else out)
        ok, out = run("scripts/check_manuscript.py", "--tables", tmp / "tables")
        check("numbers against the manuscript", ok, "\n" + out)
        ok, out = run("scripts/make_figures.py", "--out", tmp / "figures", "--trajectories", tmp / "none.json")
        check("make_figures.py without raw data (Fig. 3 skipped)", ok and len(list((tmp / "figures").glob("*.pdf"))) == 4 and "skipped fig3" in out, "" if ok else out)
    print(f"{failures} failures")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
