from __future__ import annotations

import subprocess
import sys


def test_spatial_lfc_import_does_not_load_optional_metric_families():
    code = """
import sys
import scdice_metrics.metrics.spatial_lfc as api
assert api.__name__ == 'scdice_metrics.metrics.spatial_lfc'
assert 'scdice_metrics.metrics._disentanglement' not in sys.modules
assert 'fairlearn' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
