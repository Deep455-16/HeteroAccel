# Installing, Updating and Releasing HydroXL

## Installation types

| | Packaged installation | Git checkout |
|---|---|---|
| What it is | `hydroxl` from a release archive | `./hydroxl` launcher + `build/hydroxl-cli` |
| Decided by | `HYDROXL_PACKAGED=ON` at build time | everything else |
| `update` does | download, verify, replace the executable | fast-forward, rebuild, test, replace the executable |
| Previous version | `hydroxl.previous` next to it | `build/hydroxl-cli.previous` |

### Install with one command

`scripts/install.sh` and `scripts/install.ps1` do everything below and put the program on the `PATH`: [guide](../guides/INSTALL.md).
They take the newest release from `releases/latest/download/SHA256SUMS`, so they work only after the first release.

### Install a package by hand

Choose `macos-arm64`, `macos-x86_64`, `linux-x86_64`, `linux-arm64` or `windows-x86_64`, and the
[release](https://github.com/Deep455-16/HeteroAccel/releases) version:

```bash
V=0.37.0 P=macos-arm64
curl -fLO https://github.com/Deep455-16/HeteroAccel/releases/download/v$V/hydroxl-$V-$P.tar.gz
curl -fLO https://github.com/Deep455-16/HeteroAccel/releases/download/v$V/SHA256SUMS
shasum -a 256 --ignore-missing -c SHA256SUMS     # Linux: sha256sum --ignore-missing -c SHA256SUMS
tar -xzf hydroxl-$V-$P.tar.gz
cd hydroxl-$V-$P && ./hydroxl version
```

Windows (PowerShell; compare the hash with `SHA256SUMS`):

```powershell
$V = "0.37.0"
curl.exe -fLO "https://github.com/Deep455-16/HeteroAccel/releases/download/v$V/hydroxl-$V-windows-x86_64.tar.gz"
Get-FileHash "hydroxl-$V-windows-x86_64.tar.gz"
tar.exe -xzf "hydroxl-$V-windows-x86_64.tar.gz"
cd "hydroxl-$V-windows-x86_64"; .\hydroxl.exe version
```

A package keeps settings, models and results in the user's folder: [configuration](../reference/CONFIGURATION.md#where-the-settings-are).

What the packages contain: macOS arm64 has Metal; the others run on the **CPU only** (build from source for
CUDA or Vulkan). x86-64 packages need a CPU with AVX2, Linux packages glibc 2.35 or later, macOS packages
macOS 14 or later, and Linux arm64 packages Armv8.2 with dot product and FP16. There is no Windows ARM64 package.

## Update commands

| Command | Packaged | Checkout |
|---|---|---|
| `hydroxl update --check` | show the available release | show incoming commits |
| `hydroxl update [--yes]` | install the latest stable release | fast-forward and rebuild |
| `hydroxl update --rollback` | swap with the previous executable | same; sources stay as they are |
| `hydroxl update --version X.Y.Z` | install that release, also an older one | refused |
| `hydroxl update --channel nightly` | install the current nightly | refused |

Updates need the system's `curl` and `tar` (both ship with macOS, Windows 10+ and nearly every Linux).

**Packaged.** The order is: manifest → signature (if a release key is built in) → confirmation → disk space →
download → size and SHA-256 → path check of the archive → executable format → trial run in the
work folder → atomic replacement → trial run in place. A failure at any step leaves or restores the working version.
Only the executable, its `.previous` copy and the temporary `.hydroxl-update/` beside them are written.

**Checkout.** Refused when tracked files are modified, when local commits have diverged, or when an incoming
file already exists untracked. Git is only asked to `fetch` and `merge --ff-only`. The new CLI is built as
`hydroxl-cli-staged` with the build directory's cached options, must start and report the new commit, and must
pass `test_hydroxl_cli`; only then does it replace the installed one. If that fails the sources stay at the
new commit and the old executable stays installed; run `update` again after fixing the cause.

If Windows loses power in the instant between the two renames, the working executable is
`.hydroxl-update\old`; move it back to `hydroxl.exe`.

## Trust model

- Downloads use HTTPS with certificate checks; `~/.curlrc` is ignored. Downloaded scripts are never run.
- `manifest.json` carries the SHA-256 of every package. Without a signature this protects against damaged
  downloads, not against someone who can modify the GitHub release.
- With a key in `apps/hydroxl-cli/src/release_keys.inc`, clients refuse manifests without a valid Ed25519
  signature. The first key was added for 0.37.0, before the first release. Its private half is only in the repository
  secret `HYDROXL_SIGNING_KEY` and with the owner, offline. Older builds from source never check signatures.
- Every published file has a GitHub build attestation: `gh attestation verify FILE --repo Deep455-16/HeteroAccel`.

How the key was set up (once, by the repository owner):

```bash
python3 scripts/release_tool.py keygen ~/hydroxl-release.key       # prints the public key line
# add that line to apps/hydroxl-cli/src/release_keys.inc and commit it
gh secret set HYDROXL_SIGNING_KEY < ~/hydroxl-release.key          # then store the file offline
```

To replace a key, first ship a release that trusts both the old and the new one.

## Making a release

1. Set `VERSION` in the top-level `CMakeLists.txt`. `python3 tests/docs/test_version.py` lists the other places that name the version.
   Change them too. Write short notes in `docs/development/release-notes/X.Y.Z.md`; without them, the release lists its commits.
   Commit, and wait for CI.
2. Rehearse: `gh workflow run release.yml -f mode=dry-run` builds and tests every package, publishing nothing.
3. `git tag -a vX.Y.Z -m "HydroXL X.Y.Z" && git push origin vX.Y.Z`. The tag must match `VERSION`.
4. `gh workflow run installers.yml -f published=true` runs the one-line install with the published release on all three systems.
5. After the **first** release: in `README.md` and `docs/guides/INSTALL.md`, put the one-line install first and remove "available with the next release".

`gh workflow run release.yml -f mode=nightly` refreshes the `nightly` pre-release.

The packages for macOS are built in `release.yml` itself. They do not depend on `ENABLE_MACOS_RUNNER`, which only switches the macOS jobs of `ci.yml`.

Release files: the packages, `manifest.json`, `manifest.json.sig` (when signing is set up) and `SHA256SUMS`.

## Tests

```bash
ctest --test-dir build -R "test_(hydroxl_(cli|updat|first)|install_script)" --output-on-failure
```

`tests/update/test_update.py` runs complete updates of a small self-replacing program built from the real
engine, and the line about newer versions. `tests/install/test_install.py` runs the installers against a release on the same
computer. `scripts/test_update_e2e.py --build DIR` does the same with the real CLI; the release workflow runs both on every
platform it packages.
