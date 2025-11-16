import importlib.util
import pathlib


def load_module_from_path(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("diagmod", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_diagnostics_creates_output(tmp_path):
    repo_dir = pathlib.Path(__file__).resolve().parent.parent
    script_path = repo_dir / 'diagnose_agent_vs_sim.py'
    mod = load_module_from_path(script_path)
    out_file = tmp_path / 'diag_out.csv'
    df = mod.run_diagnostics(output_csv=str(out_file))
    assert not df.empty
    assert 'agent_total_pnl' in df.columns
    assert out_file.exists()
