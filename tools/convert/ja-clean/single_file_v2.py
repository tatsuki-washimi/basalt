"""Finalize a newly converted single-file Qwen4 pack for Basalt v0.7.3."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path("tools").resolve()))
from model_file import HEADER_BYTES, ModelFile, build_header  # noqa: E402


def finalize(path: Path) -> None:
    pack = ModelFile(str(path), versions=(3,), one_file=True)
    if len(pack.parts) != 1 or json.loads(pack.read("meta"))["version"] != 2:
        raise ValueError("Expected one file with v2 metadata")
    table = [(name, 0, *section) for name, section in pack.sections.items()]
    header = build_header(0, 0, bytes(32), path.stat().st_size, table, version=2)
    with path.open("r+b") as target:
        old = target.read(HEADER_BYTES)
        if old[HEADER_BYTES - 1:] != b"\0" or old[64:] != header[64:]:
            raise ValueError("Unexpected v3 section table")
        with path.with_suffix(".v3-header").open("xb") as backup:
            backup.write(old)
            backup.flush()
            os.fsync(backup.fileno())
        target.seek(0)
        target.write(header[:64])
        target.flush()
        os.fsync(target.fileno())
    if ModelFile(str(path), versions=(2,)).sections != pack.sections:
        raise ValueError("Section table changed")


if __name__ == "__main__":
    finalize(Path(sys.argv[1]))
