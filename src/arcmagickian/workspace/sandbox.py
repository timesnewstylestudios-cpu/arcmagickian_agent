"""Jail every filesystem path to one workspace directory.

Absolute paths, ``..`` components, and symlinks whose target leaves the
workspace are rejected. Symlinks that stay inside the workspace are
followed. The ``.arcmagickian`` directory is reserved for caches and
checkpoints; user-facing tools cannot read or write it.
"""

from __future__ import annotations

import os
from pathlib import Path

from arcmagickian.errors import SandboxError

PRIVATE_DIR = ".arcmagickian"
_MAX_PATH = 4096
_MAX_FILE_BYTES = 8_000_000


class Workspace:
    """A directory the agent is allowed to touch."""

    def __init__(self, root: str | Path) -> None:
        raw = Path(root).expanduser()
        self.root = raw.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir():
            raise SandboxError(f"workspace is not a directory: {self.root}")

    def resolve(self, user_path: str, *, allow_private: bool = False) -> Path:
        parts = self._parts(user_path, allow_private=allow_private)
        if not parts:
            return self.root
        current = self.root
        for index, part in enumerate(parts):
            if current.is_symlink():
                target = Path(os.path.realpath(current))
                self._require_inside(target, "symlink escapes workspace")
                if not target.is_dir():
                    raise SandboxError("symlink escapes workspace")
                current = target
            nxt = current / part
            if nxt.is_symlink():
                target = Path(os.path.realpath(nxt))
                self._require_inside(target, "symlink escapes workspace")
                remaining = index < len(parts) - 1
                if remaining and not target.is_dir():
                    raise SandboxError("path escapes workspace")
                current = target
            elif nxt.exists():
                current = nxt
            else:
                current = current.joinpath(*parts[index:])
                break
        final = Path(os.path.abspath(current))
        self._require_inside(final, "path escapes workspace")
        return final

    def read_prefix(self, user_path: str, limit: int = 4096, *, allow_private: bool = False) -> bytes:
        path = self.resolve(user_path, allow_private=allow_private)
        if not path.is_file():
            raise SandboxError(f"not a file: {user_path}")
        with path.open("rb") as handle:
            return handle.read(limit)

    def remove(self, user_path: str) -> None:
        """Delete one file inside the workspace. Symlinks are unlinked, not their targets, when the link itself is inside."""

        parts = self._parts(user_path, allow_private=False)
        if not parts:
            raise SandboxError("refusing to delete the workspace")
        lexical = self.root.joinpath(*parts)
        if lexical.is_symlink():
            self._require_inside(Path(os.path.realpath(lexical)), "symlink escapes workspace")
            lexical.unlink()
            return
        path = self.resolve(user_path)
        if path == self.root or path == self.root.resolve():
            raise SandboxError("refusing to delete the workspace")
        if not path.is_file():
            raise SandboxError(f"not a file: {user_path}")
        path.unlink()

    def read_bytes(self, user_path: str, *, allow_private: bool = False) -> bytes:
        path = self.resolve(user_path, allow_private=allow_private)
        if not path.is_file():
            raise SandboxError(f"not a file: {user_path}")
        size = path.stat().st_size
        if size > _MAX_FILE_BYTES:
            raise SandboxError(f"file is {size} bytes; the limit is {_MAX_FILE_BYTES}")
        return path.read_bytes()

    def read_text(self, user_path: str, *, allow_private: bool = False) -> str:
        path = self.resolve(user_path, allow_private=allow_private)
        if not path.is_file():
            raise SandboxError(f"not a file: {user_path}")
        size = path.stat().st_size
        if size > _MAX_FILE_BYTES:
            raise SandboxError(f"file is {size} bytes; the limit is {_MAX_FILE_BYTES}")
        return path.read_text(encoding="utf-8", errors="replace")

    def write_text(
        self,
        user_path: str,
        content: str,
        *,
        overwrite: bool = False,
        allow_private: bool = False,
        dry_run: bool = False,
    ) -> str:
        if not isinstance(content, str):
            raise SandboxError("content must be text")
        encoded = content.encode("utf-8")
        if len(encoded) > _MAX_FILE_BYTES:
            raise SandboxError(f"content is {len(encoded)} bytes; the limit is {_MAX_FILE_BYTES}")
        path = self.resolve(user_path, allow_private=allow_private)
        self._require_inside(path.parent, "path escapes workspace")
        relative = self.relative(path)
        if path.exists() and not path.is_file():
            raise SandboxError(f"not a file: {user_path}")
        if path.is_file() and not overwrite:
            current = path.read_bytes()
            if current == encoded:
                return relative
            raise SandboxError(f"file exists: {relative} (pass overwrite to replace it)")
        if dry_run:
            return relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.parent.is_symlink():
            self._require_inside(Path(os.path.realpath(path.parent)), "symlink escapes workspace")
        path.write_bytes(encoded)
        self._require_inside(Path(os.path.realpath(path)), "symlink escapes workspace")
        return relative

    def write_bytes(
        self,
        user_path: str,
        content: bytes,
        *,
        overwrite: bool = False,
        allow_private: bool = False,
    ) -> str:
        if len(content) > _MAX_FILE_BYTES:
            raise SandboxError(f"content is {len(content)} bytes; the limit is {_MAX_FILE_BYTES}")
        # Reuse the text path's existence checks via a private binary write.
        path = self.resolve(user_path, allow_private=allow_private)
        relative = self.relative(path)
        if path.is_file() and not overwrite:
            if path.read_bytes() == content:
                return relative
            raise SandboxError(f"file exists: {relative} (pass overwrite to replace it)")
        if path.exists() and not path.is_file():
            raise SandboxError(f"not a file: {user_path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        self._require_inside(Path(os.path.realpath(path)), "symlink escapes workspace")
        return relative

    def list_files(self, user_path: str = ".", *, include_private: bool = False) -> list[str]:
        base = self.resolve(user_path, allow_private=include_private)
        if not base.is_dir():
            raise SandboxError(f"not a directory: {user_path}")
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            current = Path(dirpath)
            if current.is_symlink():
                dirnames[:] = []
                continue
            dirnames[:] = [
                name
                for name in dirnames
                if include_private or name != PRIVATE_DIR
            ]
            for name in filenames:
                full = current / name
                if full.is_symlink():
                    try:
                        self._require_inside(Path(os.path.realpath(full)), "skip")
                    except SandboxError:
                        continue
                try:
                    found.append(self.relative(full))
                except SandboxError:
                    continue
        found.sort()
        return found

    def relative(self, path: Path) -> str:
        absolute = Path(os.path.abspath(path))
        self._require_inside(absolute, "path escapes workspace")
        try:
            rel = absolute.relative_to(self.root)
        except ValueError:
            rel = absolute.resolve().relative_to(self.root.resolve())
        text = rel.as_posix()
        return "." if text in ("", ".") else text

    def private_path(self, *parts: str) -> Path:
        cleaned = [part for part in parts if part not in ("", ".")]
        if any(part in ("..", PRIVATE_DIR) or "/" in part or "\\" in part for part in cleaned):
            raise SandboxError("invalid private path")
        user = "/".join((PRIVATE_DIR, *cleaned))
        return self.resolve(user, allow_private=True)

    def _parts(self, user_path: str, *, allow_private: bool) -> list[str]:
        if not isinstance(user_path, str) or user_path.strip() == "":
            raise SandboxError("path is required")
        if len(user_path) > _MAX_PATH:
            raise SandboxError("path is too long")
        if "\x00" in user_path or "\n" in user_path or "\r" in user_path:
            raise SandboxError("path contains a forbidden character")
        raw = Path(user_path)
        if raw.is_absolute() or raw.drive or raw.root not in ("",):
            raise SandboxError("absolute paths are not allowed")
        seps = ["/", "\\"] if os.name == "nt" else ["/"]
        text = user_path
        for sep in seps:
            text = text.replace(sep, "/")
        parts: list[str] = []
        for part in text.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                raise SandboxError("path traversal is not allowed")
            if part.endswith(":") or any(ch in part for ch in "<>|?*"):
                raise SandboxError("invalid path component")
            parts.append(part)
        if not parts:
            # "." (and strings made only of slashes and dots) address the workspace root.
            return []
        if not allow_private and parts[0] == PRIVATE_DIR:
            raise SandboxError("reserved path")
        return parts

    def _require_inside(self, path: Path, message: str) -> None:
        try:
            Path(os.path.abspath(path)).resolve().relative_to(self.root.resolve())
        except ValueError as exc:
            raise SandboxError(message) from exc
