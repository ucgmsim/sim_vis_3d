#!/usr/bin/env -S uv run
"""Drop a file's pages from the page cache (posix_fadvise DONTNEED; no root needed).

For cold-start measurements: ``uv run scripts/drop_page_cache.py STORE [STORE ...]``.
Pages another process has mapped or dirtied may stay resident.
"""

import os
import sys


def main(paths: list[str]) -> int:
    """Advise the kernel to drop every page of each file."""
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fdatasync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
