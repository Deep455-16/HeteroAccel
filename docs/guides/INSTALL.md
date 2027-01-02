# Installing and removing

> **The one-line install is available with the next release.** Until then, [build from source](../development/BUILDING.md).

## macOS and Linux

```bash
curl -fsSL https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.sh | sh
```

With options:

```bash
curl -fsSL https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.sh | sh -s -- --version 0.37.0
```

| Option | Meaning |
|---|---|
| `--version X.Y.Z` | This version instead of the newest |
| `--no-path` | Do not change the settings of your shell |
| `--uninstall` | Remove the program; models, settings and results stay |

## Windows

🟡 **Not tested on a real PC yet.** In PowerShell:

```powershell
irm https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.ps1 | iex
```

With options:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.ps1))) -Version 0.37.0
```

The options are `-Version X.Y.Z`, `-NoPath` and `-Uninstall`.

The package for Windows uses the **CPU only**. The fastest CPU code needs an ARM processor, so Intel and AMD processors run older, slower code. For Vulkan or CUDA,
[build from source](../development/BUILDING.md).

## What your computer needs

| System | Needed | The package uses |
|---|---|---|
| macOS 14 or newer, Apple silicon | – | GPU (Metal) and CPU |
| macOS 14 or newer, Intel | AVX2 | CPU |
| Linux, x86-64 | glibc 2.35 (Ubuntu 22.04, Debian 12), AVX2 | CPU |
| Linux, ARM | glibc 2.35, Armv8.2 with dot products and half precision | CPU |
| Windows 10 or 11, x86-64 | AVX2 | CPU |

The installer checks this first and explains what is missing. There is no package for Windows on ARM.

## What it does

1. It downloads the newest release over HTTPS and compares its checksum (SHA-256). See [what that protects against](../../SECURITY.md#the-installers).
2. It starts the program once to see that it runs here.
3. It installs it for you alone. No administrator rights are needed.
4. It adds the program to your `PATH`, once, so that `hydroxl` works in every folder. On macOS and Linux you may need to open a new terminal; it says so.

| | macOS and Linux | Windows |
|---|---|---|
| Program | `~/.local/share/hydroxl/app/`, linked from `~/.local/bin/hydroxl` | `%LOCALAPPDATA%\Programs\HydroXL\` |
| Settings, models, results | `~/.local/share/hydroxl/data/` | `%LOCALAPPDATA%\HydroXL\` |

Run the same command again to repair an installation or to get the newest version. For normal updates, `hydroxl update` is enough.

## The first start

`hydroxl chat` asks whether it may look for models on your computer. [How that works](MODELS.md).

## Updating

```bash
hydroxl update             # install the newest version
hydroxl update --check     # only look
hydroxl update --rollback  # back to the version before
```

The old version is kept until the new one has started successfully. Your settings, models and results are not touched.

## Removing

Use `--uninstall` or `-Uninstall` as above. Your data stays, and the command names the folder. Delete it yourself if you no longer need it.
