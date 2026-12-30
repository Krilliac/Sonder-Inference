"""Offline tests. Native headers and downloads are inert, synthetic fixtures."""

import hashlib
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import bundle_standalone_runner as bundler

REPO_ROOT = SCRIPTS_DIR.parent
RUNBOOK = REPO_ROOT / "docs" / "runbooks" / "standalone-release-quickstarts.md"
URL = "https://releases.example.invalid/runner/v1"
NAMES = ("Orrery-MoE-8x1B", "Orrery-MoE-16x1B", "orrery-zero-1b-gqa")
WIN = "sonder-infer-v1-windows-x86_64.zip"
LINUX = "sonder-infer-v1-linux-x86_64.tar.gz"
GUIDE = "QUICKSTART_SNIPPETS.md"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pe(library=False, machine=0x8664):
    data = bytearray(128)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, 64)
    data[64:68] = b"PE\0\0"
    struct.pack_into("<H", data, 68, machine)
    struct.pack_into("<H", data, 86, 0x2002 if library else 2)
    struct.pack_into("<H", data, 88, 0x20B)
    return bytes(data) + b"synthetic PE header only"


def elf(kind=2, machine=62, entry=0x1000):
    data = bytearray(64)
    data[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HH", data, 16, kind, machine)
    struct.pack_into("<Q", data, 24, entry)
    return bytes(data) + b"synthetic ELF header only"


@pytest.fixture
def work(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "work"
    root.mkdir()
    with monkeypatch.context() as env:
        env.chdir(root)
        for key in ("TEMP", "TMP", "TMPDIR"):
            env.setenv(key, str(root))
        Path("win.bin").write_bytes(pe())
        Path("linux.bin").write_bytes(elf())
        Path("LICENSE").write_bytes(b"License\r\n")
        Path("NOTICE").write_bytes("Notice \u00a9\n".encode())
        yield root
    shutil.rmtree(root, ignore_errors=True)


def options(*args, out="release"):
    return [
        "--version", "v1", "--license", "LICENSE", "--notice", "NOTICE",
        "--release-url", URL + "/", "--out", out, *args,
    ]


def reject(args, capsys, message):
    with pytest.raises(SystemExit) as failure:
        bundler.main(args)
    assert failure.value.code == 2
    assert message in capsys.readouterr().err
    assert not list(Path.cwd().glob(".sonder-stage-*"))


def assert_manifest(raw, expected):
    assert raw.decode().splitlines(keepends=True) == [
        f"{digest(expected[key])}  {key}\n" for key in sorted(expected)
    ]


def test_both_archives_round_trip_and_exact_contents(work):
    Path("runtime.dll").write_bytes(pe(library=True))
    Path("libbackend.so.1.2").write_bytes(elf(kind=3, entry=0))
    Path("vendor.txt").write_bytes(b"Other terms\n")
    Path("unrelated.env").write_bytes(b"never include this")
    # Exercise multiple chunks without reading real compiled binaries or model data.
    Path("win.bin").write_bytes(pe() + b"a" * (bundler.CHUNK + 9))
    Path("linux.bin").write_bytes(elf() + b"b" * (bundler.CHUNK + 9))
    assert bundler.main(options(
        "--windows", "win.bin", "--linux", "linux.bin", "--extra-notice", "vendor.txt",
        "--windows-lib", "runtime.dll", "--linux-lib", "libbackend.so.1.2",
    )) == 0
    out = work / "release"
    assert {p.name for p in out.iterdir()} == {WIN, LINUX, GUIDE, "SHA256SUMS"}
    assert_manifest((out / "SHA256SUMS").read_bytes(),
                    {n: (out / n).read_bytes() for n in (WIN, LINUX, GUIDE)})
    with zipfile.ZipFile(out / WIN) as archive:
        assert archive.testzip() is None
        windows = {entry.filename: archive.read(entry) for entry in archive.infolist()}
        assert len(windows) == len(archive.infolist())
    with tarfile.open(out / LINUX, "r:gz") as archive:
        members = archive.getmembers()
        assert all(m.isfile() and m.uid == m.gid == 0 for m in members)
        assert {m.name for m in members if m.mode & 0o111} == {"sonder-infer"}
        assert archive.getmember("sonder-infer").mode == 0o755
        linux = {m.name: archive.extractfile(m).read() for m in members}
        assert len(linux) == len(members)
    for files, runner, source, runtime in [
        (windows, "sonder-infer.exe", "win.bin", "runtime.dll"),
        (linux, "sonder-infer", "linux.bin", "libbackend.so.1.2"),
    ]:
        assert set(files) == {
            runner, runtime, "README.md", "licenses/vendor.txt", "LICENSE", "NOTICE", "SHA256SUMS"
        }
        manifest = files.pop("SHA256SUMS")
        assert_manifest(manifest, files)
        assert files[runner] == Path(source).read_bytes()
        assert files[runtime] == Path(runtime).read_bytes()
        for name in ("LICENSE", "NOTICE", "licenses/vendor.txt"):
            assert files[name] == (work / Path(name).name).read_bytes()
        readme = files["README.md"].decode()
        assert str(work) not in readme
        assert all(f"{name}.gguf" in readme for name in NAMES)
        assert readme.count(f"{runner} generate --backend llamacpp --model") == 3
        assert ("LD_LIBRARY_PATH" in readme) == (runner == "sonder-infer")


def test_reproducible_and_no_clobber(work, capsys):
    args = ["--windows", "win.bin", "--linux", "linux.bin"]
    bundler.main(options(*args))
    os.utime("win.bin", (1700000000, 1700000000))
    os.utime("linux.bin", (1800000000, 1800000000))
    bundler.main(options(*args, out="other release"))
    reject(options(*args), capsys, "already exists")
    for path in (work / "release").iterdir():
        assert path.read_bytes() == (work / "other release" / path.name).read_bytes()


@pytest.mark.parametrize("platform,source,header,ext,shell", [
    ("windows", "win.bin", pe(machine=0xAA64), ".zip", "powershell"),
    ("linux", "linux.bin", elf(kind=3, machine=183), ".tar.gz", "bash"),
])
def test_real_cli_arm64_single_platform(work, platform, source, header, ext, shell):
    Path(source).write_bytes(header)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS_DIR / "bundle_standalone_runner.py"),
         *options("--arch", "arm64", "--" + platform, source)],
        capture_output=True, text=True, env=env, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    archive = f"sonder-infer-v1-{platform}-arm64{ext}"
    out = work / "release"
    assert {p.name for p in out.iterdir()} == {archive, GUIDE, "SHA256SUMS"}
    guide = (out / GUIDE).read_text("utf-8")
    assert [s for s, _ in commands(guide)] == [shell] * 3
    assert guide.count(URL + "/" + archive) == 3


def commands(text):
    return re.findall(r"^```(bash|powershell)\n([^\n]+)\n```$", text, re.MULTILINE)


def test_checked_in_template_in_sync():
    guide = RUNBOOK.read_text("utf-8")
    assert guide == bundler.render_snippets()
    assert "python scripts/bundle_standalone_runner.py " in guide
    assert len(commands(guide)) == 6
    for shell, line in commands(guide):
        platform = "WINDOWS" if shell == "powershell" else "LINUX"
        assert f"SONDER_{platform}_URL" in line and f"SONDER_{platform}_SHA256" in line
        assert sum(f"{name}.gguf" in line for name in NAMES) == 1


@pytest.mark.parametrize("remote", [0, 1, 3])
def test_pinned_one_liners(work, remote):
    args = ["--windows", "win.bin", "--linux", "linux.bin"]
    for name in NAMES[:remote]:
        args += ["--model", name, f"{URL}/files/{name}.gguf", digest(name.encode()).upper()]
    bundler.main(options(*args))
    guide = (work / "release" / GUIDE).read_text("utf-8")
    lines = commands(guide)
    assert len(lines) == 6 and str(work) not in guide
    for i, (shell, line) in enumerate(lines):
        name = NAMES[i // 2]
        archive = [WIN, LINUX][i % 2]
        assert URL + "/" + archive in line
        assert digest((work / "release" / archive).read_bytes()) in line
        assert f"{name}.gguf" in line
        assert (f"{URL}/files/{name}.gguf" in line) == (i // 2 < remote)
        assert (digest(name.encode()) in line) == (i // 2 < remote)
        assert "generate --backend llamacpp --model " in line
        assert "--max-tokens 64" in line and "--prompt " in line
        assert "CUDA_VISIBLE_DEVICES" in line and "-1" in line
        assert "iex" not in line.lower() and "| sh" not in line
        if shell == "powershell":
            assert "irm -UseBasicParsing" in line and "-OutFile" in line
            assert line.index("Get-FileHash") < line.index("Expand-Archive") < line.index("generate")
            assert "finally" in line and "$LASTEXITCODE" in line
        else:
            words = shlex.split(line)
            assert "curl" in words and "--proto-redir" in words
            assert line.index("sha256sum") < line.index("tar -xzf") < line.index("generate")
            assert "&&" in line and "trap " in line and "LD_LIBRARY_PATH=" in line


@pytest.mark.parametrize("args,problem", [
    ([], "--windows and/or --linux"),
    (["--windows", "absent"], "absent"),
    (["--linux", "win.bin"], "linux x86_64"),
    (["--windows", "linux.bin"], "windows x86_64"),
    (["--windows", "win.bin", "--arch", "arm64"], "windows arm64"),
    (["--linux", "linux.bin", "--windows-lib", "bad.dll"], "requires --windows"),
    (["--linux", "linux.bin", "--linux-lib", "config.env"], "runtime library"),
    (["--linux", "linux.bin", "--linux-lib", "bad name.so"], "unsafe archive"),
    (["--linux", "linux.bin", "--extra-notice", "nul.md"], "unsafe archive"),
    (["--windows", "win.bin", "--version", "../v1"], "invalid release version"),
    (["--windows", "win.bin", "--linux", "LICENSE"], "linux x86_64"),
    (["--linux", "linux.bin", "--notice", "."], "regular file"),
    (["--linux", "linux.bin", "--model", "bad", URL, "a" * 64], "unknown or repeated"),
    (["--linux", "linux.bin", "--model", NAMES[0], URL, "0" * 63], "invalid SHA-256"),
    (["--linux", "linux.bin", "--model", NAMES[0], URL, "g" * 64], "invalid SHA-256"),
    (["--linux", "linux.bin"] + ["--model", NAMES[1], URL, "a" * 64] * 2, "unknown or repeated"),
])
def test_invalid_inputs_leave_no_release(work, args, problem, capsys):
    reject(options(*args), capsys, problem)
    assert not (work / "release").exists()


@pytest.mark.parametrize("bad", [
    "http://example.org", "https://a.invalid/' ; echo hi", "https://a.invalid/$(date)",
    "https://x.invalid/../payload", "https://x.invalid/\n", "https://x.invalid:99999/a",
    "https://user:password@x.invalid", "https://x.invalid/path?token=private", "file:///a",
])
def test_unsafe_url_cannot_enter_commands(work, bad, capsys):
    for flags in [["--release-url", bad], ["--model", NAMES[0], bad, "b" * 64]]:
        reject(options("--linux", "linux.bin", *flags), capsys, "error:")
    assert not (work / "release").exists()


@pytest.mark.parametrize("name", ["abc.gguf", "weights.SAFETENSORS", "m.pt", "a.gguf.txt"])
def test_model_paths_refused_before_open(work, name, monkeypatch, capsys):
    original = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name != name
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    reject(options("--windows", name), capsys, "not a release input")
    reject(options("--linux", "linux.bin", "--notice", name), capsys, "not a release input")


@pytest.mark.parametrize("bad", [b"", b"  \n", b"text\x00data", b"\xff"])
def test_empty_or_binary_notice(work, bad, capsys):
    Path("NOTICE").write_bytes(bad)
    reject(options("--linux", "linux.bin"), capsys, "error:")
    assert not Path("release").exists()


def test_library_validation_and_duplicate_case(work, capsys):
    Path("foo.dll").write_bytes(pe())
    reject(options("--windows", "win.bin", "--windows-lib", "foo.dll"), capsys, "shared library")
    Path("second").mkdir()
    for name in ["foo.dll", "second/FOO.dll"]:
        Path(name).write_bytes(pe(library=True))
    reject(options("--windows", "win.bin", "--windows-lib", "foo.dll",
                   "--windows-lib", "second/FOO.dll"), capsys, "duplicate")


def test_linux_shared_object_cannot_replace_runner(work, capsys):
    Path("library").write_bytes(elf(kind=3, entry=0))
    reject(options("--linux", "library"), capsys, "executable header")


def test_duplicate_extra_notice_basename(work, capsys):
    Path("vendor").mkdir()
    Path("vendor/notice").write_text("additional attribution")
    reject(options("--linux", "linux.bin", "--extra-notice", "NOTICE",
                   "--extra-notice", "vendor/notice"), capsys, "duplicate archive filename")


def test_mid_write_error_cleans_staging_only(work, capsys, monkeypatch):
    Path("unrelated.txt").write_text("keep")

    def interrupted(path, platform, files):
        path.write_bytes(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(bundler, "write_archive", interrupted)
    reject(options("--linux", "linux.bin"), capsys, "interrupted")
    assert not Path("release").exists() and Path("unrelated.txt").read_text() == "keep"


# Exercise the host's generated shell line without a network or native runner.
# Keep the real checksum, extraction and cleanup commands. Replace only the
# downloader, native command and model suffix with local test equivalents.
PS_STUB = r"""
$ErrorActionPreference = 'Stop'
function Copy-TestAsset([switch]$UseBasicParsing, $Uri, $OutFile) {
    if ($Uri.EndsWith('.zip')) { Copy-Item -LiteralPath $env:TEST_ARCHIVE -Destination $OutFile }
    elseif ($Uri.EndsWith('.sample')) { Copy-Item -LiteralPath 'download.sample' -Destination $OutFile }
    else { throw 'Unexpected download' }
}
function Invoke-TestRunner {
    if (-not (Test-Path -LiteralPath "$d\bin\sonder-infer.exe")) { throw 'Missing runner' }
    if ($env:CUDA_VISIBLE_DEVICES -ne '-1') { throw 'CPU environment missing' }
    if ((Get-Content -LiteralPath $m -Raw) -ne 'inert') { throw 'Wrong input' }
    if (($args -join ' ') -ne "generate --backend llamacpp --model $m --prompt $env:TEST_PROMPT --max-tokens 64") {
        throw "Unexpected arguments $args"
    }
    'simulated generation'
    $global:LASTEXITCODE = [int]$env:TEST_STATUS
}
"""

BASH_STUB = r"""
copy_test_asset() {
    while [[ $# -gt 0 && "$1" != -o ]]; do shift; done
    [[ $# == 4 && "$3" == -- ]] || return 1
    case "$4" in
        *.tar.gz) cp -- "$TEST_ARCHIVE" "$2" ;;
        *.sample) cp -- download.sample "$2" ;;
        *) return 1 ;;
    esac
}
invoke_test_runner() {
    [[ -x "$d/sonder-infer" && "$CUDA_VISIBLE_DEVICES" == -1 && "$LD_LIBRARY_PATH" == "$d" ]] || return 1
    [[ $(cat "$m") == inert && "$*" == "generate --backend llamacpp --model $m --prompt $TEST_PROMPT --max-tokens 64" ]] || return 1
    echo 'simulated generation'
    return "$TEST_STATUS"
}
"""


@pytest.mark.parametrize("case", ["local", "hosted", "bad-archive", "bad-model", "runner-error"])
def test_host_shell_offline_simulation(work, case):
    name = NAMES[0]
    args = ["--windows", "win.bin", "--linux", "linux.bin"]
    if case == "local":
        Path(name + ".sample").write_bytes(b"inert")
    else:
        Path("download.sample").write_bytes(b"corrupt" if case == "bad-model" else b"inert")
        args += ["--model", name, URL + "/download.gguf", digest(b"inert")]
    bundler.main(options(*args))
    guide = Path("release", GUIDE).read_text("utf-8")
    windows = os.name == "nt"
    archive = work / "release" / (WIN if windows else LINUX)
    if case == "bad-archive":
        archive.write_bytes(b"corrupt")
    line = commands(guide)[0 if windows else 1][1].replace(".gguf", ".sample")
    if windows:
        assert line.count("irm -UseBasicParsing") == line.count(r'& "$d\bin\sonder-infer.exe"') == 1
        line = line.replace("irm -UseBasicParsing", "Copy-TestAsset -UseBasicParsing")
        line = line.replace(r'& "$d\bin\sonder-infer.exe"', "Invoke-TestRunner")
        argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", PS_STUB + line]
    else:
        assert line.count("curl -q") == line.count('"$d/sonder-infer"') == 1
        line = line.replace("curl -q", "copy_test_asset -q")
        line = line.replace('"$d/sonder-infer"', "invoke_test_runner")
        argv = ["bash", "--noprofile", "--norc", "-c", BASH_STUB + line]
    before = set(work.iterdir())
    result = subprocess.run(
        argv, text=True, capture_output=True, timeout=25, check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        env=dict(os.environ, TEST_ARCHIVE=str(archive), TEST_PROMPT=bundler.PROMPT,
                 TEST_STATUS="9" if case == "runner-error" else "0"),
    )
    assert (result.returncode == 0) == (case in {"local", "hosted"}), result.stderr
    if case.startswith("bad-"):
        assert "SHA-256" in result.stderr, result.stderr
        assert "simulated generation" not in result.stdout
    else:
        assert "simulated generation" in result.stdout, result.stderr
    assert set(work.iterdir()) == before
