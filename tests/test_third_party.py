import subprocess
import sys


def test_meta_action_core_imports_without_trajdata_or_torch():
    code = (
        "import sys\n"
        "import meta_action.processor.longitudinal.segmentation, meta_action.processor.longitudinal.classification\n"
        "import meta_action.processor.lateral.segmentation, meta_action.processor.lateral.classification\n"
        "from meta_action.cleaning import clean_longitudinal_segments, clean_lateral_segments\n"
        "bad = [m for m in ('trajdata', 'torch') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
