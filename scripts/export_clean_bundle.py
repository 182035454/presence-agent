"""Export a clean Presence Agent portfolio, or verify an existing ZIP/directory.

python scripts/export_clean_bundle.py --out D:/deliveries/presence.zip
python scripts/export_clean_bundle.py --verify-only D:/deliveries/presence.zip
Verification compares with --src, or with a previously recorded --expect-sha256.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = frozenset("""
README.md DESIGN.md BENCHMARKS.md .env.example .gitignore start.bat
backend/requirements.txt backend/pyproject.toml frontend/index.html frontend/package.json
frontend/tsconfig.json frontend/vite.config.ts frontend/public/avatar.vrm
frontend/public/ASSETS_CREDITS.md frontend/public/mmd/README.md
""".split())
TREES = ("backend/app", "backend/scripts", "backend/tests", "frontend/src", "frontend/scripts",
         "frontend/public/animations", "frontend/public/libs", "frontend/public/vision")
BANNED = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
MMD = "frontend/public/mmd"


def allowed(name, directory=False):
    parts = name.split("/")
    for part in parts:
        low = part.casefold()
        if (not part or part in (".", "..") or part.endswith((" ", "."))
                or any(ord(c) < 32 or c in '\\:<>"|?*' for c in part)
                or low in BANNED or low.endswith((".pmx", ".db", ".db-wal", ".db-shm", ".pyc"))
                or ((low == ".env" or low.startswith(".env.")) and name != ".env.example")):
            return False
    if "mmd" in (s.casefold() for s in parts):
        return name == (MMD if directory else MMD + "/README.md")
    if directory:
        return any(p.startswith(name + "/") for p in (*REQUIRED, *TREES)) or any(
            name == root or name.startswith(root + "/") for root in TREES)
    return (name in REQUIRED or any(name.startswith(root + "/") for root in TREES)
            or (len(parts) == 2 and parts[0] == "frontend"
                and parts[1].startswith("package") and parts[1].endswith(".json")))


def disk_files(root, strict=False):
    def visit(folder, prefix):
        for path in sorted(folder.iterdir(), key=lambda p: p.name):
            name = prefix + path.name
            # Reject private names before opening, statting or descending into them.
            if not (allowed(name) or allowed(name, True)):
                if strict:
                    raise ValueError("unexpected bundle entry")
                continue
            info = path.lstat()
            linked = (stat.S_ISLNK(info.st_mode)
                      or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            if not linked and stat.S_ISDIR(info.st_mode) and allowed(name, True):
                yield from visit(path, name + "/")
            elif not linked and stat.S_ISREG(info.st_mode) and allowed(name):
                yield name, path
            elif strict:
                raise ValueError("unexpected link or file type")
    yield from visit(root, "")


def entry(data):
    return len(data), hashlib.sha256(data).hexdigest()


def summary(records):
    missing = sorted(REQUIRED - records.keys())
    empty = [root for root in TREES if not any(n.startswith(root + "/") for n in records)]
    if missing or empty:
        raise ValueError("missing delivery entries: " + ", ".join(missing + empty))
    if len({k.casefold() for k in records}) != len(records):
        raise ValueError("case-colliding bundle entries")
    digest = hashlib.sha256()
    for name, (size, sha) in sorted(records.items()):
        digest.update(f"{name}\0{size}\0{sha}\n".encode("utf-8"))
    return dict(files=len(records), bytes=sum(n for n, _ in records.values()), content_sha256=digest.hexdigest())


def write_zip(target, files):
    records = {}
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in files:
            data = path.read_bytes()
            info = zipfile.ZipInfo(name)  # reproducible timestamp, no local paths or ownership
            info.create_system = 3
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
            records[name] = entry(data)
    return records


def zip_records(bundle):
    records, seen = {}, set()
    with zipfile.ZipFile(bundle) as archive:
        for item in archive.infolist():
            directory = item.is_dir()
            name = item.filename[:-1] if directory else item.filename
            kind = stat.S_IFMT(item.external_attr >> 16)
            if (item.orig_filename != item.filename or not allowed(name, directory)
                    or name.casefold() in seen or (directory and item.file_size)
                    or kind not in (0, stat.S_IFDIR if directory else stat.S_IFREG)):
                raise ValueError("unexpected, unsafe or duplicate archive entry")
            seen.add(name.casefold())
            if not directory:
                records[name] = entry(archive.read(item))  # also verifies ZIP CRC
    return records


def artifact_hash(bundle, content_hash):
    if isinstance(bundle, Path):
        if bundle.is_dir():
            return content_hash
        with bundle.open("rb") as stream:
            return artifact_hash(stream, content_hash)
    bundle.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: bundle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def verify(bundle, expected_content=None, expected_hash=None):
    if isinstance(bundle, Path) and bundle.is_dir():
        records = {name: entry(p.read_bytes()) for name, p in disk_files(bundle, strict=True)}
    else:
        records = zip_records(bundle)
    report = summary(records)
    content = report["content_sha256"]
    digest = artifact_hash(bundle, content)
    if (expected_content and content != expected_content) or (expected_hash and digest != expected_hash):
        raise ValueError("bundle differs from reference SHA-256")
    return {**report, "sha256": digest, "gate": "PASS"}


def export(src, out, check=True):
    src = src.resolve(strict=True)
    parent = (out.parent if out else Path(tempfile.gettempdir())).resolve()
    if parent == src or src in parent.parents or (out and out.resolve().is_relative_to(src)):
        raise ValueError("choose an output outside the source tree")
    parent.mkdir(parents=True, exist_ok=True)
    if out is None:
        out = Path(tempfile.mkdtemp(prefix="presence-delivery-", dir=parent)) / "presence-agent.zip"
    out = out.absolute()
    as_zip = out.suffix.lower() == ".zip"
    existing_empty = out.is_dir() and not as_zip and not out.is_symlink() and not any(out.iterdir())
    if os.path.lexists(out) and not existing_empty:
        raise ValueError("output already exists; choose a new ZIP or an empty directory")
    with tempfile.TemporaryDirectory(prefix=".presence-export-", dir=out.parent) as work:
        draft = Path(work) / "bundle"
        files = disk_files(src)
        if as_zip:
            records = write_zip(draft, files)
        else:
            draft.mkdir()
            records = {}
            for name, path in files:
                data = path.read_bytes()
                target = draft / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                records[name] = entry(data)
        report = summary(records)
        content = report["content_sha256"]
        report = verify(draft, expected_content=content) if check else {
            **report, "sha256": artifact_hash(draft, content), "gate": "SKIPPED"}
        if existing_empty:
            out.rmdir()
        try:
            draft.rename(out)
        except OSError:
            if existing_empty:
                out.mkdir(exist_ok=True)
            raise
    return out, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path)
    group.add_argument("--verify-only", "--check", type=Path, metavar="BUNDLE")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--expect-sha256", help="trusted SHA-256 of ZIP bytes or a directory content manifest")
    args = parser.parse_args(argv)
    try:
        if args.verify_only:
            ref = args.expect_sha256
            if not ref:
                files = disk_files(args.src)
                if args.verify_only.is_dir():
                    ref = summary({n: entry(p.read_bytes()) for n, p in files})["content_sha256"]
                else:
                    # A canonical ZIP digest catches payload hidden in comments or after the central directory.
                    with io.BytesIO() as original:
                        write_zip(original, files)
                        ref = artifact_hash(original, None)
            report = verify(args.verify_only, expected_hash=ref)
        else:
            out, report = export(args.src, args.out, args.verify)
            if args.out is None:
                print(f"Output: {out}")
        print(json.dumps(report))
        return 0
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        print(json.dumps({"gate": "FAIL", "error": str(exc) if isinstance(exc, ValueError) else type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
