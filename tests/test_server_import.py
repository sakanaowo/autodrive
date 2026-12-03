import subprocess
import sys


def test_server_import_does_not_load_torch():
    code = "import sys, tagdrive.server.app; sys.exit(1 if 'torch' in sys.modules else 0)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr or "torch was imported by tagdrive.server.app"
