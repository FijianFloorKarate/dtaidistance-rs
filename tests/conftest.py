"""Print a parity summary at the end of the pytest session."""
import sys


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    mod = sys.modules.get("test_parity") or sys.modules.get("tests.test_parity")
    if mod is None:
        return
    s = mod.STATS
    tr = terminalreporter
    tr.section("dtaidistance_rs parity summary (vs dtaidistance 2.5.1)")

    def rate(ok, n):
        return f"{ok}/{n} ({100.0 * ok / n:.1f}%)" if n else "n/a"

    tr.write_line(f"distance values compared      : {s['distance_cases']}"
                  f"  bit-identical: {rate(s['distance_exact'], s['distance_cases'])}")
    tr.write_line(f"warping_paths matrices        : {s['matrix_cases']}"
                  f"  bit-identical: {rate(s['matrix_exact'], s['matrix_cases'])}")
    tr.write_line(f"paths (best_path/warping_path): {s['path_cases']}"
                  f"  exact tuple match: {rate(s['path_exact'], s['path_cases'])}")
    tr.write_line(f"distance matrices             : {s['dm_cases']}"
                  f"  bit-identical: {rate(s['dm_exact'], s['dm_cases'])}")
    tr.write_line(f"bitwise vs C (use_c=True)     : {s['c_cases']}"
                  f"  bit-identical: {rate(s['c_exact'], s['c_cases'])}")
    tr.write_line(f"max abs diff: {s['max_abs_diff']:.3e}   max rel diff: {s['max_rel_diff']:.3e}")
