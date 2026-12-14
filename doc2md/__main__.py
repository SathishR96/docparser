import sys

if sys.version_info < (3, 11):
    sys.exit(f"doc2md needs Python 3.11 or newer; this is {sys.version.split()[0]} ({sys.executable}).\n"
             "Amazon Linux 2023 / RHEL / Fedora: sudo dnf install python3.11 python3.11-pip\n"
             "Ubuntu / Debian: sudo apt install python3.11 python3.11-venv\n"
             "then: python3.11 -m venv .venv && . .venv/bin/activate && pip install -e .")

from .cli import main  # noqa: E402

raise SystemExit(main())
