"""Reproduce the two K-SCSL studies and compare the complete tables. Python 3.10+."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

base = Path(__file__).resolve().parent / 'research'

def check(name, cwd, *args):
    subprocess.run([sys.executable, '-B', str(base / name), *args], cwd=cwd, check=True)

def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.reader(f))

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        check('verify_kscsl.py', work)
        check('verify_graphs.py', work)
        check('verify_port_action.py', work)
        check('verify_koide_flow.py', work)
        check('verify_free_cell.py', work)
        check('verify_simplex_orbit.py', work)
        check('verify_jordan_parity.py', work)
        check('verify_corner.py', work)
        check('verify_albert.py', work)
        check('verify_mass_operator.py', work)
        check('verify_delta_cp.py', work)
        check('verify_multi.py', work)
        check('verify_port_rays.py', work)
        check('verify_winding.py', work)
        check('compare_nufit61.py', work)
        check('axis.py', work, '--csv', 'axis.csv')
        if rows(Path(work) / 'axis.csv') != rows(base / 'axis.csv'):
            raise ValueError('Generated table differs: axis.csv')
        for script, table in [('verify_hidden.py', 'states.csv'), ('cycles.py', 'cycles.csv')]:
            check(script, work, '--csv')
            if rows(Path(work) / table) != rows(base / table):
                raise ValueError(f'Generated table differs: {table}')
        if len(sys.argv) > 1:
            check('crosscheck.py', work, str(Path(sys.argv[1]).resolve()))
    print('K-SCSL PASS | 54 equilibrium rows and 351 cycles reproduced')
