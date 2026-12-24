"""Prepare only the archived P0 drives, without loading intervention packages."""
from pathlib import Path
from types import SimpleNamespace
import sys
from scripts.p0_common import build_cache

source, data, output, device, sessions = sys.argv[1:]
build_cache(SimpleNamespace(checkpoint=Path(source), data_root=Path(data),
                            output=Path(output), device=device, sessions=int(sessions),
                            read_workers=4, encoder_chunk=4096))
