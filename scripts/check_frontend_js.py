"""Extract inline <script> bodies from the frontend HTML files and
syntax-check them with node --check."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def check(path: Path) -> int:
    html = path.read_text()
    scripts = re.findall(
        r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>",
        html,
        flags=re.DOTALL,
    )
    failures = 0
    for index, body in enumerate(scripts):
        if not body.strip():
            continue
        with tempfile.NamedTemporaryFile(
            "w", suffix=".js", delete=False
        ) as handle:
            handle.write(body)
            temp = handle.name
        result = subprocess.run(
            ["node", "--check", temp], capture_output=True, text=True
        )
        if result.returncode != 0:
            failures += 1
            print(f"--- {path.name} script #{index} FAILED ---")
            print(result.stderr[:2500])
        else:
            print(f"{path.name} script #{index}: OK")
    return failures


def main() -> int:
    total = 0
    # Every page with an inline script is checked: the mobile app's
    # voice code once broke silently because only index/share were on
    # this list.
    for path in sorted(FRONTEND.glob("*.html")):
        total += check(path)
    print("ALL OK" if total == 0 else f"{total} script(s) FAILED")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
