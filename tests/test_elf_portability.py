import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import check_elf_portability as elf


DYNAMIC = """Dynamic section at offset 0x220 contains 3 entries:
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN/../lib]
 0x0000000000000000 (NULL)               0x0
"""


def version_info(glibc: str, glibcxx: str = "3.4.29") -> str:
    return f"""Version symbols section '.gnu.version' contains 3 entries:
  000:   0 (*local*)       2 (GLIBC_{glibc})    3 (GLIBCXX_{glibcxx})

Version definition section '.gnu.version_d' contains 1 entry:
  000000: Rev: 1  Flags: none  Index: 1  Cnt: 1  Name: GLIBC_9.99

Version needs section '.gnu.version_r' contains 2 entries:
  000000: Version: 1  File: libc.so.6  Cnt: 1
  0x0010:   Name: GLIBC_{glibc}  Flags: none  Version: 2
  0x0020: Version: 1  File: libstdc++.so.6  Cnt: 2
  0x0030:   Name: GLIBCXX_{glibcxx}  Flags: none  Version: 3
  0x0040:   Name: GLIBCXX_3.4.9  Flags: none  Version: 4
"""


class PortabilityTest(unittest.TestCase):
    def cli(self, dynamic: str, versions: str, *options: str) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "program").write_bytes(elf.ELF_MAGIC)
            (root / "README").write_text("plain text")
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["check_elf_portability.py", str(root), *options]),
                patch.object(elf, "readelf", side_effect=[dynamic, versions]) as readelf,
                contextlib.redirect_stdout(stdout),
            ):
                code = elf.main()
                self.assertEqual([call.args[0] for call in readelf.call_args_list], ["-d", "-V"])
        return code, json.loads(stdout.getvalue())

    def test_jammy_accepts_2_34_and_rejects_2_38(self):
        code, receipt = self.cli(DYNAMIC, version_info("2.34"), "--max-glibc", "2.35")
        self.assertEqual(code, 0)
        self.assertEqual(receipt["elf_count"], 1)
        self.assertEqual(receipt["max_required"], {"GLIBC": "2.34", "GLIBCXX": "3.4.29"})
        code, receipt = self.cli(DYNAMIC, version_info("2.38"), "--max-glibc", "2.35")
        self.assertEqual(code, 1)
        self.assertEqual(receipt["files"][0]["abi_violations"], {"GLIBC": {"required": "2.38", "ceiling": "2.35"}})

    def test_report_only_reports_both_abi_ceiling_violations(self):
        code, receipt = self.cli(DYNAMIC, version_info("2.38", "3.4.32"), "--report-only")
        self.assertEqual(code, 0)
        self.assertEqual(set(receipt["files"][0]["abi_violations"]), {"GLIBC", "GLIBCXX"})
        code, _ = self.cli(DYNAMIC, version_info("2.38", "3.4.32"), "--max-glibc", "2.39", "--max-glibcxx", "3.4.33")
        self.assertEqual(code, 0)

    def test_hard_failures_apply_in_report_only(self):
        dynamic = DYNAMIC + """ 0x0001 (NEEDED) Shared library: [libssl.so.3]
 0x0001 (NEEDED) Shared library: [libcrypto.so.4]
 0x0001 (NEEDED) Shared library: [libroctx64.so.4]
 0x0001 (NEEDED) Shared library: [librocprofiler-sdk-roctx.so.1]
 0x000f (RPATH) Library rpath: [$ORIGIN:/usr/../home/build:/tmp/link:/tmpfiles/lib]
 0x001d (RUNPATH) Library runpath: [//tmp/artifacts]
"""
        code, receipt = self.cli(dynamic, version_info("2.34"), "--report-only")
        self.assertEqual(code, 1)
        self.assertEqual(receipt["forbidden_needed_count"], 4)
        self.assertEqual(receipt["build_host_path_count"], 3)

    def test_no_version_requirements_for_static_elf(self):
        self.assertEqual(elf.parse_required_versions("No version information found in this file."),
                         {"GLIBC": None, "GLIBCXX": None})


if __name__ == "__main__":
    unittest.main()
