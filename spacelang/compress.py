from __future__ import annotations

import gzip
import io
import os
from pathlib import Path
import zlib

from .errors import EncodingError

MAX_UNPACK_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap against gzip bombs


def pack_bytes(source: bytes) -> bytes:
    return gzip.compress(source, mtime=0)


def unpack_bytes(source: bytes, *, max_bytes: int = MAX_UNPACK_BYTES) -> bytes:
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(source), mode="rb") as reader:
            data = reader.read(max_bytes + 1)
    except (OSError, EOFError, zlib.error) as exc:
        raise EncodingError(line=0, ip=0, msg=f"invalid gzip SpaceLang file: {exc}") from exc
    if len(data) > max_bytes:
        raise EncodingError(
            line=0,
            ip=0,
            msg=f"decompressed SpaceLang payload exceeds {max_bytes} bytes",
        )
    return data


def pack_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    source_path = Path(src)
    destination_path = Path(dst)
    compressed = pack_bytes(source_path.read_bytes())
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_bytes(compressed)


def unpack_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    source_path = Path(src)
    destination_path = Path(dst)
    data = unpack_bytes(source_path.read_bytes())
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_bytes(data)


__all__ = ["MAX_UNPACK_BYTES", "pack_bytes", "unpack_bytes", "pack_file", "unpack_file"]
