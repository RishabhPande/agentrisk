"""analyze_real.py must run on a fresh clone, where paper/gen/ does not exist yet."""
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_real_agent_tables_build_without_paper_gen(tmp_path):
    shutil.copy(ROOT / "analyze_real.py", tmp_path)
    (tmp_path / "live").mkdir()
    shutil.copy(ROOT / "live" / "real_agent_sessions.csv", tmp_path / "live")
    (tmp_path / "results").mkdir()
    for path in (ROOT / "results").glob("real_agents_*.csv"):
        shutil.copy(path, tmp_path / "results")

    subprocess.run([sys.executable, "analyze_real.py"], cwd=tmp_path, check=True)

    gen = tmp_path / "paper" / "gen"
    for name in ("tab_real.tex", "tab_real_tel.tex", "numbers_real.tex"):
        assert (gen / name).read_text().strip(), name
