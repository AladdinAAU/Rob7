"""Exercise the installed FAST-LIO executable's SIGINT cleanup without sensors."""
from pathlib import Path
import signal
import subprocess
import time

import pytest

packages = pytest.importorskip('ament_index_python.packages')


def test_fastlio_sigint_exits_cleanly(tmp_path):
    executable = Path(packages.get_package_prefix('fast_lio')) / 'lib/fast_lio/fastlio_mapping'
    config = Path(packages.get_package_share_directory('x30_fastlio')) / 'config/x30_sim.yaml'
    output = tmp_path / 'fastlio.log'
    with output.open('w') as stream:
        process = subprocess.Popen([str(executable), '--ros-args', '--params-file', str(config)],
                                   cwd=tmp_path, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if 'Node init finished.' in output.read_text():
                    break
                assert process.poll() is None, output.read_text()
                time.sleep(0.05)
            else:
                pytest.fail('FAST-LIO did not initialize: ' + output.read_text())
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=15) == 0, output.read_text()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
