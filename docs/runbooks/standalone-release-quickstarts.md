# Run Orrery with sonder-infer

**Release template.** No public download is assumed. Use the publisher's generated
guide for commands with the release URLs and hashes filled in. To use these lines
directly, set the pair for your OS from a trusted release record in your shell.

| Shell | Full HTTPS archive URL | SHA-256 (64 lowercase hex digits) |
| --- | --- | --- |
| PowerShell | `$env:SONDER_WINDOWS_URL` (ZIP) | `$env:SONDER_WINDOWS_SHA256` |
| Bash | `SONDER_LINUX_URL` (tar.gz) | `SONDER_LINUX_SHA256` |

Choose the CPU build for your machine and one model below. Copy the entire line
into Windows PowerShell 5.1+ or Linux Bash with curl, GNU sha256sum, tar and gzip.
No compiler, Python, admin rights or background server is needed.

Use a trusted copy of this guide. Each line verifies SHA-256 before extraction or
use of a download. It unpacks to a temporary directory and removes downloaded files
on exit. Allow enough space and executable permissions there. Local models stay
in place. The first prompt is bounded to 64 generated tokens.

Use a complete GGUF supported by the runner's `llamacpp` backend, including any
required Orrery patches. A training checkpoint or expert delta alone won't work.
Keep the model's license and attribution terms separate from the runner's.

## Orrery-MoE-8x1B

Start in the directory containing your trusted `Orrery-MoE-8x1B.gguf`.
Edit the filename in the command if your export has a different name.

### Windows PowerShell

```powershell
& { $ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; function Get-CheckedAsset($u,$h,$f) { if ($u -notmatch '^https://' -or $h -notmatch '^[a-f0-9]{64}$') { throw 'Need HTTPS and SHA-256' }; irm -UseBasicParsing -Uri $u -OutFile $f; if ((Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash -ne $h) { throw 'SHA-256 mismatch' } }; $m=(Get-Item -LiteralPath '.\Orrery-MoE-8x1B.gguf').FullName; $old=$env:CUDA_VISIBLE_DEVICES; $d=(New-Item -ItemType Directory -Path ([IO.Path]::Combine([IO.Path]::GetTempPath(),[IO.Path]::GetRandomFileName()))).FullName; try { $env:CUDA_VISIBLE_DEVICES="-1"; $z="$d\runner.zip"; Get-CheckedAsset $env:SONDER_WINDOWS_URL $env:SONDER_WINDOWS_SHA256 $z; Expand-Archive -LiteralPath $z -DestinationPath "$d\bin"; & "$d\bin\sonder-infer.exe" generate --backend llamacpp --model $m --prompt 'Write a Python function that adds two integers.' --max-tokens 64; if ($LASTEXITCODE) { throw "sonder-infer exit $LASTEXITCODE" } } finally { $env:CUDA_VISIBLE_DEVICES=$old; Remove-Item -LiteralPath $d -Recurse -Force } }
```

### Linux Bash

```bash
( set -u; get_checked() { curl -q -gfsSL --proto '=https' --proto-redir '=https' -o "$3" -- "$1" && got=$(sha256sum < "$3") && [[ "$got" == "$2  -" ]] || { echo 'Download or SHA-256 check failed' >&2; return 1; }; }; m='./Orrery-MoE-8x1B.gguf'; [[ -f "$m" ]] || { echo "Missing $m" >&2; exit 1; }; d=$(mktemp -d) || exit 1; trap 'rm -rf -- "$d"' EXIT; get_checked "$SONDER_LINUX_URL" "$SONDER_LINUX_SHA256" "$d/runner.tar.gz" && tar -xzf "$d/runner.tar.gz" -C "$d" && CUDA_VISIBLE_DEVICES=-1 LD_LIBRARY_PATH="$d" "$d/sonder-infer" generate --backend llamacpp --model "$m" --prompt 'Write a Python function that adds two integers.' --max-tokens 64 )
```

## Orrery-MoE-16x1B

Start in the directory containing your trusted `Orrery-MoE-16x1B.gguf`.
Edit the filename in the command if your export has a different name.

### Windows PowerShell

```powershell
& { $ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; function Get-CheckedAsset($u,$h,$f) { if ($u -notmatch '^https://' -or $h -notmatch '^[a-f0-9]{64}$') { throw 'Need HTTPS and SHA-256' }; irm -UseBasicParsing -Uri $u -OutFile $f; if ((Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash -ne $h) { throw 'SHA-256 mismatch' } }; $m=(Get-Item -LiteralPath '.\Orrery-MoE-16x1B.gguf').FullName; $old=$env:CUDA_VISIBLE_DEVICES; $d=(New-Item -ItemType Directory -Path ([IO.Path]::Combine([IO.Path]::GetTempPath(),[IO.Path]::GetRandomFileName()))).FullName; try { $env:CUDA_VISIBLE_DEVICES="-1"; $z="$d\runner.zip"; Get-CheckedAsset $env:SONDER_WINDOWS_URL $env:SONDER_WINDOWS_SHA256 $z; Expand-Archive -LiteralPath $z -DestinationPath "$d\bin"; & "$d\bin\sonder-infer.exe" generate --backend llamacpp --model $m --prompt 'Write a Python function that adds two integers.' --max-tokens 64; if ($LASTEXITCODE) { throw "sonder-infer exit $LASTEXITCODE" } } finally { $env:CUDA_VISIBLE_DEVICES=$old; Remove-Item -LiteralPath $d -Recurse -Force } }
```

### Linux Bash

```bash
( set -u; get_checked() { curl -q -gfsSL --proto '=https' --proto-redir '=https' -o "$3" -- "$1" && got=$(sha256sum < "$3") && [[ "$got" == "$2  -" ]] || { echo 'Download or SHA-256 check failed' >&2; return 1; }; }; m='./Orrery-MoE-16x1B.gguf'; [[ -f "$m" ]] || { echo "Missing $m" >&2; exit 1; }; d=$(mktemp -d) || exit 1; trap 'rm -rf -- "$d"' EXIT; get_checked "$SONDER_LINUX_URL" "$SONDER_LINUX_SHA256" "$d/runner.tar.gz" && tar -xzf "$d/runner.tar.gz" -C "$d" && CUDA_VISIBLE_DEVICES=-1 LD_LIBRARY_PATH="$d" "$d/sonder-infer" generate --backend llamacpp --model "$m" --prompt 'Write a Python function that adds two integers.' --max-tokens 64 )
```

## orrery-zero-1b-gqa

Start in the directory containing your trusted `orrery-zero-1b-gqa.gguf`.
Edit the filename in the command if your export has a different name.

### Windows PowerShell

```powershell
& { $ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; function Get-CheckedAsset($u,$h,$f) { if ($u -notmatch '^https://' -or $h -notmatch '^[a-f0-9]{64}$') { throw 'Need HTTPS and SHA-256' }; irm -UseBasicParsing -Uri $u -OutFile $f; if ((Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash -ne $h) { throw 'SHA-256 mismatch' } }; $m=(Get-Item -LiteralPath '.\orrery-zero-1b-gqa.gguf').FullName; $old=$env:CUDA_VISIBLE_DEVICES; $d=(New-Item -ItemType Directory -Path ([IO.Path]::Combine([IO.Path]::GetTempPath(),[IO.Path]::GetRandomFileName()))).FullName; try { $env:CUDA_VISIBLE_DEVICES="-1"; $z="$d\runner.zip"; Get-CheckedAsset $env:SONDER_WINDOWS_URL $env:SONDER_WINDOWS_SHA256 $z; Expand-Archive -LiteralPath $z -DestinationPath "$d\bin"; & "$d\bin\sonder-infer.exe" generate --backend llamacpp --model $m --prompt 'Write a Python function that adds two integers.' --max-tokens 64; if ($LASTEXITCODE) { throw "sonder-infer exit $LASTEXITCODE" } } finally { $env:CUDA_VISIBLE_DEVICES=$old; Remove-Item -LiteralPath $d -Recurse -Force } }
```

### Linux Bash

```bash
( set -u; get_checked() { curl -q -gfsSL --proto '=https' --proto-redir '=https' -o "$3" -- "$1" && got=$(sha256sum < "$3") && [[ "$got" == "$2  -" ]] || { echo 'Download or SHA-256 check failed' >&2; return 1; }; }; m='./orrery-zero-1b-gqa.gguf'; [[ -f "$m" ]] || { echo "Missing $m" >&2; exit 1; }; d=$(mktemp -d) || exit 1; trap 'rm -rf -- "$d"' EXIT; get_checked "$SONDER_LINUX_URL" "$SONDER_LINUX_SHA256" "$d/runner.tar.gz" && tar -xzf "$d/runner.tar.gz" -C "$d" && CUDA_VISIBLE_DEVICES=-1 LD_LIBRARY_PATH="$d" "$d/sonder-infer" generate --backend llamacpp --model "$m" --prompt 'Write a Python function that adds two integers.' --max-tokens 64 )
```

## Generate a release guide

From Python 3.10+ with the prebuilt CPU files and their actual LICENSE and NOTICE
in the working directory, run the following command. Substitute the version and
trusted release directory URL. The `.invalid` example is intentionally offline.

```text
python scripts/bundle_standalone_runner.py --version 1.0.0 --windows sonder-infer.exe --linux sonder-infer --license LICENSE --notice NOTICE --release-url https://releases.example.invalid/v1.0.0 --out dist/v1.0.0
```

Omit an unavailable platform. Use `--arch arm64` for Arm instead of x86_64.
Supply CPU-only builds with `SONDER_WITH_LLAMA_CPP=ON` and the patches your
exports need. The packager reads native headers only. Verify the backend,
dependencies and target OS compatibility separately before publication.

Repeat `--windows-lib` or `--linux-lib` for each required runtime file and
`--extra-notice` for additional license texts. To include a model download,
provide `--model NAME HTTPS_URL SHA256` once per hosted model. Use public,
permanent URLs without credentials, queries or fragments. Packaging is offline.
Publish the generated archive names unchanged under the specified URL and
distribute the generated guide and SHA256SUMS through a trusted channel.
