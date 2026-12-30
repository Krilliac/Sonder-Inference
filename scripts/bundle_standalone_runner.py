#!/usr/bin/env python3
"""Package prebuilt CPU sonder-infer releases offline. Python 3.10+, stdlib only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import stat
import struct
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import BinaryIO, NamedTuple
from urllib.parse import urlsplit
from uuid import uuid4

MODELS = ("Orrery-MoE-8x1B", "Orrery-MoE-16x1B", "orrery-zero-1b-gqa")
RUNNERS = {"windows": "sonder-infer.exe", "linux": "sonder-infer"}
MACHINES = {"x86_64": (0x8664, 62), "arm64": (0xAA64, 183)}
CHUNK = 1024 * 1024
PROMPT = "Write a Python function that adds two integers."
PROHIBITED = re.compile(r"\.(?:gguf|safetensors|pt|pth|ckpt)(?:\.|$)", re.IGNORECASE)


class Download(NamedTuple):
    url: str
    sha256: str


def public_url(value: str) -> str:
    """Only literal, public HTTPS URLs safe inside both shells' single quotes."""
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]+)?(?:/[A-Za-z0-9._~/-]*)?", value):
        raise ValueError("use a public HTTPS URL without credentials, query, or fragment")
    parts = urlsplit(value)
    if (not parts.hostname.strip(".") or parts.port == 0
            or any(p in {".", ".."} for p in parts.path.split("/"))):
        raise ValueError("invalid HTTPS host, port or path")
    return value


def checked_file(path: Path) -> Path:
    if PROHIBITED.search(path.name) or ":" in path.name:
        raise ValueError(f"not a release input: {path.name}")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or not info.st_size
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"expected a nonempty regular file, not a link: {path}")
    return path


def check_native(path: Path, platform: str, arch: str, *, library: bool) -> None:
    """Catch platform/architecture mixups without executing the supplied file."""
    pe_machine, elf_machine = MACHINES[arch]
    with checked_file(path).open("rb") as src:
        head = src.read(64)
        if platform == "windows" and len(head) == 64 and head.startswith(b"MZ"):
            src.seek(int.from_bytes(head[60:64], "little"))
            pe = src.read(26)
            if len(pe) == 26 and pe.startswith(b"PE\0\0"):
                machine, flags, magic = struct.unpack_from("<H16xHH", pe, 4)
                if (machine == pe_machine and magic == 0x20B and flags & 2
                        and bool(flags & 0x2000) == library):
                    return
        elif platform == "linux" and len(head) == 64 and head.startswith(b"\x7fELF\x02\x01"):
            kind, machine, entry = struct.unpack_from("<HH4xQ", head, 16)
            # PIE and shared libraries both use ET_DYN. A runner needs an entry point.
            valid_role = kind == 3 if library else kind in (2, 3) and entry != 0
            if machine == elf_machine and valid_role:
                return
    role = "shared library" if library else "executable"
    raise ValueError(f"expected a {platform} {arch} {role} header: {path.name}")


def notice_text(path: Path) -> bytes:
    with checked_file(path).open("rb") as src:
        data = src.read(4 * CHUNK + 1)
    if (len(data) > 4 * CHUNK or b"\0" in data
            or not data.decode("utf-8-sig").strip()):
        raise ValueError(f"expected nonblank UTF-8 notice text up to 4 MiB: {path.name}")
    return data


def readme(version: str, platform: str, arch: str, has_libs: bool) -> bytes:
    prefix = "./"
    if platform == "windows":
        prefix = ".\\"
    elif has_libs:
        prefix = 'LD_LIBRARY_PATH="$PWD" ./'
    exe = prefix + RUNNERS[platform]
    commands = "\n".join(
        f'{exe} generate --backend llamacpp --model "./{name}.gguf" '
        f'--prompt "{PROMPT}" --max-tokens 64' for name in MODELS
    )
    shell = "powershell" if platform == "windows" else "bash"
    return f"""# sonder-infer {version} for {platform} {arch}

Use the prebuilt CPU runner from the extracted directory. Keep any bundled
libraries beside it. Place one complete, compatible GGUF there, or edit its
path below. Pick one command. No compiler, Python or server is required.

~~~{shell}
{commands}
~~~

Check the archive against the publisher's trusted SHA-256 before extraction.
SHA256SUMS lists the unpacked payload. See LICENSE, NOTICE and any licenses/
files for the supplied software. Model weights are separate and subject to
their own terms. The linked llama.cpp backend must support the exact export.
""".encode()


def member_name(path: Path) -> str:
    name = path.name
    if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,89}", name)
            or name.endswith(".")
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name.split(".")[0], re.IGNORECASE)):
        raise ValueError(f"unsafe archive filename: {name}")
    return name


def payload(args: argparse.Namespace, platform: str) -> dict[str, Path | bytes]:
    runner = getattr(args, platform)
    libs = getattr(args, platform + "_lib")
    check_native(runner, platform, args.arch, library=False)
    files: dict[str, Path | bytes] = {
        RUNNERS[platform]: runner,
        "LICENSE": notice_text(args.license),
        "NOTICE": notice_text(args.notice),
        "README.md": readme(args.version, platform, args.arch, bool(libs)),
    }
    used = {name.lower() for name in files}

    def add(name: str, data: Path | bytes) -> None:
        if name.lower() in used:
            raise ValueError(f"duplicate archive filename: {name}")
        used.add(name.lower())
        files[name] = data

    pattern = r".+\.dll" if platform == "windows" else r".+\.so(?:\.[0-9]+)*"
    for path in libs:
        name = member_name(path)
        if not re.fullmatch(pattern, name, re.IGNORECASE):
            raise ValueError(f"expected a {platform} runtime library: {name}")
        check_native(path, platform, args.arch, library=True)
        add(name, path)
    for path in args.extra_notice:
        add("licenses/" + member_name(path), notice_text(path))
    return files


class HashingReader:
    """Hash exactly the bytes consumed by the archive writer."""

    def __init__(self, source: BinaryIO):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size: int) -> bytes:
        data = self.source.read(size)
        self.digest.update(data)
        return data


def checksums(entries: dict[str, str]) -> bytes:
    return "".join(f"{entries[name]}  {name}\n" for name in sorted(entries)).encode()


def write_members(archive: zipfile.ZipFile | tarfile.TarFile, files: dict[str, Path | bytes],
                  runner: str) -> None:
    hashes = {}
    for name in [*sorted(files), "SHA256SUMS"]:
        data = checksums(hashes) if name == "SHA256SUMS" else files[name]
        mode = 0o755 if name == runner else 0o644
        with (io.BytesIO(data) if isinstance(data, bytes) else data.open("rb")) as src:
            reader = HashingReader(src)
            size = len(data) if isinstance(data, bytes) else os.fstat(src.fileno()).st_size
            if isinstance(archive, zipfile.ZipFile):
                entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = (stat.S_IFREG | mode) << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.file_size = size
                with archive.open(entry, "w") as dst:
                    shutil.copyfileobj(reader, dst, CHUNK)
            else:
                entry = tarfile.TarInfo(name)
                entry.mode, entry.size, entry.mtime = mode, size, 0
                archive.addfile(entry, reader)
            if src.tell() != size or src.read(1):
                raise ValueError(f"input size changed while packaging {name}")
            hashes[name] = reader.digest.hexdigest()


def write_archive(path: Path, platform: str, files: dict[str, Path | bytes]) -> None:
    if platform == "windows":
        with zipfile.ZipFile(path, "x") as archive:
            write_members(archive, files, RUNNERS[platform])
    else:
        with (
            path.open("xb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as archive,
        ):
            write_members(archive, files, RUNNERS[platform])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def powershell_line(runner: Download | None, name: str, model: Download | None) -> str:
    asset = (f"'{runner.url}' '{runner.sha256}'" if runner
             else "$env:SONDER_WINDOWS_URL $env:SONDER_WINDOWS_SHA256")
    local = "" if model else f"$m=(Get-Item -LiteralPath '.\\{name}.gguf').FullName; "
    download = (f'$m="$d\\{name}.gguf"; Get-CheckedAsset \'{model.url}\' \'{model.sha256}\' $m; '
                if model else "")
    return (
        "& { $ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; "
        "function Get-CheckedAsset($u,$h,$f) { "
        "if ($u -notmatch '^https://' -or $h -notmatch '^[a-f0-9]{64}$') { throw 'Need HTTPS and SHA-256' }; "
        "irm -UseBasicParsing -Uri $u -OutFile $f; "
        "if ((Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash -ne $h) { throw 'SHA-256 mismatch' } }; "
        f"{local}"
        "$old=$env:CUDA_VISIBLE_DEVICES; "
        "$d=(New-Item -ItemType Directory -Path ([IO.Path]::Combine([IO.Path]::GetTempPath(),"
        "[IO.Path]::GetRandomFileName()))).FullName; "
        r'try { $env:CUDA_VISIBLE_DEVICES="-1"; $z="$d\runner.zip"; '
        f"Get-CheckedAsset {asset} $z; "
        r'Expand-Archive -LiteralPath $z -DestinationPath "$d\bin"; '
        f"{download}"
        r'& "$d\bin\sonder-infer.exe" generate --backend llamacpp --model $m '
        f"--prompt '{PROMPT}' --max-tokens 64; "
        'if ($LASTEXITCODE) { throw "sonder-infer exit $LASTEXITCODE" } '
        "} finally { $env:CUDA_VISIBLE_DEVICES=$old; Remove-Item -LiteralPath $d -Recurse -Force } }"
    )


def bash_line(runner: Download | None, name: str, model: Download | None) -> str:
    asset = (f"'{runner.url}' '{runner.sha256}'" if runner
             else '"$SONDER_LINUX_URL" "$SONDER_LINUX_SHA256"')
    local = "" if model else (
        f"m='./{name}.gguf'; " + '[[ -f "$m" ]] || { echo "Missing $m" >&2; exit 1; }; '
    )
    download = (f'm="$d/{name}.gguf" && get_checked \'{model.url}\' \'{model.sha256}\' "$m" && '
                if model else "")
    return (
        "( set -u; get_checked() { "
        "curl -q -gfsSL --proto '=https' --proto-redir '=https' "
        '-o "$3" -- "$1" && got=$(sha256sum < "$3") && [[ "$got" == "$2  -" ]] '
        "|| { echo 'Download or SHA-256 check failed' >&2; return 1; }; }; "
        f"{local}"
        """d=$(mktemp -d) || exit 1; trap 'rm -rf -- "$d"' EXIT; """
        f'get_checked {asset} "$d/runner.tar.gz" && '
        'tar -xzf "$d/runner.tar.gz" -C "$d" && '
        f"{download}"
        'CUDA_VISIBLE_DEVICES=-1 LD_LIBRARY_PATH="$d" "$d/sonder-infer" '
        f'generate --backend llamacpp --model "$m" --prompt \'{PROMPT}\' --max-tokens 64 )'
    )


def render_snippets(runners: dict[str, Download] | None = None,
                    models: dict[str, Download] | None = None) -> str:
    models = models or {}
    lines = ["# Run Orrery with sonder-infer", ""]
    if not runners:
        lines += [
            "**Release template.** No public download is assumed. Use the publisher's generated",
            "guide for commands with the release URLs and hashes filled in. To use these lines",
            "directly, set the pair for your OS from a trusted release record in your shell.",
            "",
            "| Shell | Full HTTPS archive URL | SHA-256 (64 lowercase hex digits) |",
            "| --- | --- | --- |",
            "| PowerShell | `$env:SONDER_WINDOWS_URL` (ZIP) | `$env:SONDER_WINDOWS_SHA256` |",
            "| Bash | `SONDER_LINUX_URL` (tar.gz) | `SONDER_LINUX_SHA256` |",
            "",
        ]
    lines += [
        "Choose the CPU build for your machine and one model below. Copy the entire line",
        "into Windows PowerShell 5.1+ or Linux Bash with curl, GNU sha256sum, tar and gzip.",
        "No compiler, Python, admin rights or background server is needed.",
        "",
        "Use a trusted copy of this guide. Each line verifies SHA-256 before extraction or",
        "use of a download. It unpacks to a temporary directory and removes downloaded files",
        "on exit. Allow enough space and executable permissions there. Local models stay",
        "in place. The first prompt is bounded to 64 generated tokens.",
        "",
        "Use a complete GGUF supported by the runner's `llamacpp` backend, including any",
        "required Orrery patches. A training checkpoint or expert delta alone won't work.",
        "Keep the model's license and attribution terms separate from the runner's.",
        "",
    ]
    for name in MODELS:
        model = models.get(name)
        lines += [f"## {name}", ""]
        if model:
            lines += ["This line downloads and verifies the model each time it runs.", ""]
        else:
            lines += [
                f"Start in the directory containing your trusted `{name}.gguf`.",
                "Edit the filename in the command if your export has a different name.", "",
            ]
        for platform, shell, render in [
            ("windows", "powershell", powershell_line), ("linux", "bash", bash_line)
        ]:
            if runners is not None and platform not in runners:
                continue
            runner = runners[platform] if runners else None
            lines += [
                "### Windows PowerShell" if platform == "windows" else "### Linux Bash",
                "", "```" + shell, render(runner, name, model), "```", "",
            ]
    if not runners:
        lines += [
            "## Generate a release guide", "",
            "From Python 3.10+ with the prebuilt CPU files and their actual LICENSE and NOTICE",
            "in the working directory, run the following command. Substitute the version and",
            "trusted release directory URL. The `.invalid` example is intentionally offline.", "",
            "```text",
            (
                "python scripts/bundle_standalone_runner.py --version 1.0.0 --windows sonder-infer.exe "
                "--linux sonder-infer --license LICENSE --notice NOTICE "
                "--release-url https://releases.example.invalid/v1.0.0 --out dist/v1.0.0"
            ),
            "```", "",
            "Omit an unavailable platform. Use `--arch arm64` for Arm instead of x86_64.",
            "Supply CPU-only builds with `SONDER_WITH_LLAMA_CPP=ON` and the patches your",
            "exports need. The packager reads native headers only. Verify the backend,",
            "dependencies and target OS compatibility separately before publication.", "",
            "Repeat `--windows-lib` or `--linux-lib` for each required runtime file and",
            "`--extra-notice` for additional license texts. To include a model download,",
            "provide `--model NAME HTTPS_URL SHA256` once per hosted model. Use public,",
            "permanent URLs without credentials, queries or fragments. Packaging is offline.",
            "Publish the generated archive names unchanged under the specified URL and",
            "distribute the generated guide and SHA256SUMS through a trusted channel.", "",
        ]
    return "\n".join(lines)


def bundle(args: argparse.Namespace) -> Path:
    platforms = [p for p in RUNNERS if getattr(args, p)]
    if not platforms:
        raise ValueError("supply --windows and/or --linux")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}", args.version):
        raise ValueError("invalid release version")
    base = public_url(args.release_url).rstrip("/")
    for platform in RUNNERS:
        if getattr(args, platform + "_lib") and platform not in platforms:
            raise ValueError(f"--{platform}-lib requires --{platform}")
    models = {}
    for name, url, digest in args.model:
        if name not in MODELS or name in models:
            raise ValueError(f"unknown or repeated model: {name}")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ValueError(f"invalid SHA-256 for {name}")
        models[name] = Download(public_url(url), digest.lower())

    out = args.out
    if out.exists() or out.is_symlink():
        raise ValueError(f"output already exists, choose a new release directory: {out}")
    stage = out.with_name(".sonder-stage-" + uuid4().hex)
    stage.mkdir(parents=True)
    try:
        hashes = {}
        downloads = {}
        for platform in platforms:
            extension = ".zip" if platform == "windows" else ".tar.gz"
            name = f"sonder-infer-{args.version}-{platform}-{args.arch}{extension}"
            write_archive(stage / name, platform, payload(args, platform))
            hashes[name] = sha256(stage / name)
            downloads[platform] = Download(f"{base}/{name}", hashes[name])
        guide = stage / "QUICKSTART_SNIPPETS.md"
        guide.write_bytes(render_snippets(downloads, models).encode())
        hashes[guide.name] = sha256(guide)
        (stage / "SHA256SUMS").write_bytes(checksums(hashes))
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return out


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Supply at least one native CPU build with the direct llamacpp backend. "
               "The packager checks headers only. It never starts the runner or fetches weights.",
    )
    parser.add_argument("--version", required=True, help="release label, e.g. 1.0.0")
    parser.add_argument("--arch", choices=MACHINES, default="x86_64")
    for platform, runner in RUNNERS.items():
        parser.add_argument("--" + platform, type=Path, help=f"path to the prebuilt {platform} {runner}")
        parser.add_argument("--" + platform + "-lib", type=Path, action="append", default=[],
                            help="runtime library to place next to the runner (repeatable)")
    parser.add_argument("--license", type=Path, required=True, help="Sonder-Inference LICENSE")
    parser.add_argument("--notice", type=Path, required=True, help="Sonder-Inference NOTICE")
    parser.add_argument("--extra-notice", type=Path, action="append", default=[],
                        help="additional UTF-8 license or attribution file (repeatable)")
    parser.add_argument("--release-url", required=True, help="HTTPS directory for the finished archives")
    parser.add_argument("--model", nargs=3, action="append", default=[], metavar=("NAME", "HTTPS_URL", "SHA256"),
                        help="pin a downloadable GGUF instead of a local file for " + ", ".join(MODELS))
    parser.add_argument("--out", type=Path, required=True, help="new release directory (will not overwrite)")
    args = parser.parse_args(argv)
    try:
        print(f"Wrote {bundle(args)}")
    except (OSError, ValueError, tarfile.TarError, zipfile.LargeZipFile) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
