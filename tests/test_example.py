"""The example, run as the README says to."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def test_the_example_prints_what_the_readme_says() -> None:
    readme = (HERE / "README.md").read_text()
    promised = re.search(r"```text\n(.*?)```", readme, re.S)
    assert promised is not None
    ran = subprocess.run(
        [sys.executable, "examples/sales_report.py"],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=True,
    )

    def same_name(text: str) -> str:
        return re.sub(r"agents-[0-9a-f]{10}", "agents-NAME", text)

    assert same_name(ran.stdout) == same_name(promised[1])
    assert ran.stderr == ""
