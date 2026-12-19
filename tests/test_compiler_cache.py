"""Verify depth/fusion execution requires no runtime Numba compiler cache."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import textwrap


def test_fusion_runs_without_numba_or_compiler_cache(tmp_path):
    code = textwrap.dedent('''
        import hashlib
        import json
        import sys
        import numpy as np

        for mod in ('numba', 'llvmlite'):
            sys.modules[mod] = None
        from fusion_methods.openfocus_bc import openfocus_b_impl

        rng = np.random.default_rng(177)
        frames = [rng.integers(0, 256, (40, 48, 3), dtype=np.uint8)
                  for _ in range(3)]
        result = openfocus_b_impl(frames, thread_count=1, use_gpu=False)
        digest = hashlib.sha256(result.tobytes()).hexdigest()
        leaked = [m for m in sys.modules if m.split('.', 1)[0] in ('numba', 'llvmlite') and sys.modules[m] is not None]
        print(json.dumps({'digest': digest, 'leaked': leaked}))
    ''')
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=Path(__file__).resolve().parents[1], capture_output=True,
        text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.splitlines()[-1])
    assert payload['leaked'] == []
    assert len(payload['digest']) == 64
