"""Offline validation of the host drivers and the shipping link plans."""
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
DRIVERS = ('qwen9b_qualify', 'gemma_qualify', 'muse_audit')


class QualificationBuild(unittest.TestCase):
    def test_host_drivers(self):
        with tempfile.TemporaryDirectory() as td:
            sensor = Path(td) / 'sensor'
            sensor.write_text('44000\n')
            exe = Path(td) / 'test'
            # Keep only the paths exercised by the mock. A GPU compiler and
            # backend libraries must never be required for these drivers.
            cxx = os.getenv('CXX_HOST') or shutil.which('g++-14') or 'g++'
            sp.run([cxx, '-std=c++20', '-Wall', '-Wextra', '-Werror', '-ffunction-sections',
                    '-fdata-sections', '-Wl,--gc-sections', '-Icsrc/runtime', '-Icsrc/common',
                    '-Icsrc/server', 'tests/v94/qualification.cpp',
                    *(f'csrc/runtime/{name}.cpp' for name in DRIVERS), '-o', exe],
                   cwd=ROOT, check=True)
            sp.run([exe, sensor], cwd=ROOT, timeout=10, check=True)

    def test_build_variants(self):
        with tempfile.TemporaryDirectory() as td:
            host = Path(td) / 'shared'
            for backend, arch in [('cuda', 'sm_61'), ('hip', 'gfx1030')]:
                for qualify, repro in [(1, 0), (0, 0), (0, 1)]:
                    with self.subTest(backend=backend, qualify=qualify, reproducible=repro):
                        build = Path(td) / backend
                        plan = sp.check_output([
                            'make', '-n', f'PARADOX_BACKEND={backend}', f'PARADOX_ARCH={arch}',
                            f'BUILD_DIR={build}', f'HOST_OBJ_DIR={host}', f'PARADOX_QUALIFY={qualify}',
                            f'PARADOX_REPRODUCIBLE={repro}', 'all'], cwd=ROOT, text=True)
                        commands = plan.splitlines()
                        link, = (line.split() for line in commands if line.endswith('/paradox-run'))
                        runner, = (line for line in commands if ' -c csrc/runtime/runner.cu ' in line)
                        enabled = bool(qualify or repro)
                        self.assertEqual('-DPDX_NO_QUALIFY' not in runner, enabled)
                        for name in DRIVERS:
                            obj = host / (name + '.o')
                            self.assertEqual(link.count(str(obj)), int(enabled))
                            self.assertEqual(f'-MF {obj.with_suffix(".d")} -MT {obj}' in plan, enabled)
                            self.assertEqual(f' -c csrc/runtime/{name}.cpp ' in plan, enabled)


if __name__ == '__main__':
    unittest.main()
