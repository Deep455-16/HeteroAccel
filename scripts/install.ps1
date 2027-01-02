<#
.SYNOPSIS
Installs HydroXL for the current user on Windows. No administrator rights.

.DESCRIPTION
    irm https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.ps1 | iex

With options:
    & ([scriptblock]::Create((irm https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.ps1))) -Uninstall

    -Version X.Y.Z   this version instead of the newest
    -Uninstall       remove the program; models, settings and results stay
    -NoPath          do not change the PATH

Program:  %LOCALAPPDATA%\Programs\HydroXL\hydroxl.exe
Data:     %LOCALAPPDATA%\HydroXL  (never touched here)

The download comes over HTTPS and must match the SHA-256 in the SHA256SUMS file of the same release. That shows damage,
not a forged release: the signature of a release is checked by `hydroxl update`, not here.

Everything is in functions, called on the last line: a broken download runs nothing. Errors are thrown and never end the
PowerShell window.
#>

function Get-HydroXLFile {
    # Downloads to a file. Returns $false if there is no such file. Connections break, so it tries three times, and then
    # once more with the curl of Windows, which gets through some proxies and virus scanners that stop PowerShell.
    param([string]$Url, [string]$Path)
    if ($Url -notmatch '^https://' -and $Url -notmatch '^http://127\.0\.0\.1:') { throw "Refusing to download from $Url" }
    $why = ''
    foreach ($wait in 1, 2, 0) {
        try {
            Invoke-WebRequest -Uri $Url -OutFile $Path -UseBasicParsing -ErrorAction Stop
            return $true
        } catch {
            $code = 0
            if ($_.Exception.PSObject.Properties['Response'] -and $_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
            if ($code -eq 404) { return $false }
            $why = $_.Exception.Message
        }
        Start-Sleep -Seconds $wait
    }
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    if (Test-Path -LiteralPath $curl) {
        $protocol = if ($Url -match '^https:') { '=https' } else { '=http' }  # http is for the tests
        $code = & $curl -q --proto $protocol --proto-redir $protocol --location --silent --connect-timeout 15 --write-out '%{http_code}' --output $Path $Url
        if ($LASTEXITCODE -eq 0 -and "$code" -eq '200') { return $true }
        if ($LASTEXITCODE -eq 0 -and "$code" -eq '404') { return $false }
    }
    throw "The download failed. Check your internet connection and run the command again. Address: $Url ($why)"
}

function Get-HydroXLHash {
    # SHA-256 without Get-FileHash, which Windows PowerShell does not find when it was started from PowerShell 7.
    param([string]$Path)
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $stream = [IO.File]::OpenRead($Path)
        try { return [BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '' } finally { $stream.Dispose() }
    } finally {
        $sha.Dispose()
    }
}

function Test-HydroXLPlatform {
    # Throws, with the reason, if there is no package for this computer.
    $source = 'You can build HydroXL from source: https://github.com/Deep455-16/HeteroAccel#install'
    $processor = $env:PROCESSOR_ARCHITECTURE
    if ($env:PROCESSOR_ARCHITEW6432) { $processor = $env:PROCESSOR_ARCHITEW6432 }  # a 32-bit PowerShell
    if ($processor -ne 'AMD64') { throw "There is no package for Windows on $processor. $source" }
    if (-not ('HydroXL.Processor' -as [type])) {
        Add-Type -Namespace HydroXL -Name Processor -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);'
    }
    # 40 is PF_AVX2_INSTRUCTIONS_AVAILABLE. Older versions of Windows do not know it, and say no.
    if (-not [HydroXL.Processor]::IsProcessorFeaturePresent(40)) {
        throw "The package needs a processor with AVX2. This one does not have it, or this Windows is too old to say. $source"
    }
}

function Set-HydroXLPath {
    # Adds the folder to the PATH of this user and of the open window, or removes it. Returns $true if something changed.
    [CmdletBinding(SupportsShouldProcess)]
    [OutputType([bool])]
    param([string]$Folder, [switch]$Remove)
    $same = { param($entry) $entry.Trim('"').TrimEnd('\') -ieq $Folder.TrimEnd('\') }
    $open = @($env:Path -split ';' | Where-Object { $_ -and -not (& $same $_) })
    if (-not $Remove) { $open += $Folder }
    $env:Path = $open -join ';'

    # Through the registry, because reading the PATH any other way replaces entries such as %USERPROFILE%.
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    if (-not $key) { $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment') }
    try {
        $old = [string]$key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        $entries = @($old -split ';' | Where-Object { $_ })
        $there = @($entries | Where-Object { & $same ([Environment]::ExpandEnvironmentVariables($_)) })
        if ($Remove) {
            if ($there.Count -eq 0) { return $false }
            $entries = @($entries | Where-Object { -not (& $same ([Environment]::ExpandEnvironmentVariables($_))) })
        } else {
            if ($there.Count -gt 0) { return $false }
            $entries += $Folder
        }
        if (-not $PSCmdlet.ShouldProcess('PATH of this user', 'Change')) { return $false }
        $kind = [Microsoft.Win32.RegistryValueKind]::ExpandString
        $key.SetValue('Path', ($entries -join ';'), $kind)
    } finally {
        $key.Close()
    }
    # Setting any variable this way tells running programs, such as the Explorer, to read the PATH again.
    [Environment]::SetEnvironmentVariable('HydroXLInstaller', '1', 'User')
    [Environment]::SetEnvironmentVariable('HydroXLInstaller', $null, 'User')
    return $true
}

function Uninstall-HydroXL {
    param([string]$App, [string]$Data)
    foreach ($name in 'hydroxl.exe', 'hydroxl.previous.exe', 'hydroxl.old.exe', 'LICENSE', 'LICENSE-llama.cpp', '.hydroxl-update') {
        $path = Join-Path $App $name
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force -ErrorAction Stop }
    }
    if ((Test-Path -LiteralPath $App) -and -not (Get-ChildItem -LiteralPath $App -Force)) { Remove-Item -LiteralPath $App }
    if (Set-HydroXLPath -Folder $App -Remove) { Write-Output "Removed $App from the PATH." }
    Write-Output 'HydroXL was removed.'
    if (Test-Path -LiteralPath $Data) {
        Write-Output "Your models, settings and results are still in $Data"
        Write-Output 'Delete that folder yourself if you no longer need them.'
    }
}

function Install-HydroXL {
    param([string]$Version = $env:HYDROXL_VERSION, [switch]$Uninstall, [switch]$NoPath)
    # These hold inside this function only.
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # the progress bar makes Windows PowerShell slow
    Set-StrictMode -Version 2

    if (-not $env:LOCALAPPDATA) { throw 'LOCALAPPDATA is not set.' }
    $app = Join-Path $env:LOCALAPPDATA 'Programs\HydroXL'
    $data = Join-Path $env:LOCALAPPDATA 'HydroXL'
    if ($Uninstall) {
        Uninstall-HydroXL -App $app -Data $data
        return
    }

    Test-HydroXLPlatform
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $base = 'https://github.com/Deep455-16/HeteroAccel/releases'
    if ($env:HYDROXL_INSTALL_BASE_URL) { $base = $env:HYDROXL_INSTALL_BASE_URL }
    if ($Version) {
        $Version = $Version -replace '^v', ''
        if ($Version -notmatch '^[0-9A-Za-z.-]+$') { throw "'$Version' is not a version number." }
    }

    $work = Join-Path ([IO.Path]::GetTempPath()) ('hydroxl-install-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $work | Out-Null
    try {
        $sums = Join-Path $work 'SHA256SUMS'
        if ($Version) {
            if (-not (Get-HydroXLFile "$base/download/v$Version/SHA256SUMS" $sums)) { throw "There is no HydroXL $Version with packages." }
        } elseif (-not (Get-HydroXLFile "$base/latest/download/SHA256SUMS" $sums)) {
            throw 'No HydroXL release with packages has been published yet. You can build it from source: https://github.com/Deep455-16/HeteroAccel#install'
        }
        # "<sha256>  hydroxl-<version>-windows-x86_64.tar.gz"
        $entry = Get-Content -LiteralPath $sums | Select-String -CaseSensitive -Pattern '^([0-9a-f]{64})  (hydroxl-([0-9A-Za-z.-]+)-windows-x86_64\.tar\.gz)$' | Select-Object -First 1
        if (-not $entry) { throw 'This release has no package for Windows.' }
        $want = $entry.Matches[0].Groups[1].Value
        $file = $entry.Matches[0].Groups[2].Value
        $found = $entry.Matches[0].Groups[3].Value
        if ($Version -and $found -ne $Version) { throw "The release describes version $found, not $Version." }

        Write-Output "Downloading HydroXL $found for windows-x86_64 ..."
        $archive = Join-Path $work $file
        if (-not (Get-HydroXLFile "$base/download/v$found/$file" $archive)) { throw "The package $file is missing." }
        if ((Get-HydroXLHash $archive) -ine $want) {
            throw 'The download does not match its published checksum. Nothing was installed.'
        }

        $top = "hydroxl-$found-windows-x86_64"
        # The tar of Windows itself; others, such as the one of Git, read C:\ as the name of a computer.
        & (Join-Path $env:SystemRoot 'System32\tar.exe') -xzf $archive -C $work $top
        if ($LASTEXITCODE -ne 0) { throw 'The package could not be unpacked.' }
        $new = Join-Path $work $top
        $program = Join-Path $new 'hydroxl.exe'
        if (-not (Test-Path -LiteralPath $program -PathType Leaf)) { throw 'The package does not contain the program.' }
        & $program version | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'The program does not start on this computer. Nothing was installed.' }

        New-Item -ItemType Directory -Path $app -Force | Out-Null
        $target = Join-Path $app 'hydroxl.exe'
        $old = Join-Path $app 'hydroxl.old.exe'
        if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue }
        # A program that is running cannot be replaced, but it can be renamed.
        if (Test-Path -LiteralPath $target) { Move-Item -LiteralPath $target -Destination $old -Force }
        try {
            Copy-Item -LiteralPath $program -Destination $target
        } catch {
            if (Test-Path -LiteralPath $old) { Move-Item -LiteralPath $old -Destination $target -Force }
            throw
        }
        Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
        foreach ($name in 'LICENSE', 'LICENSE-llama.cpp') {
            $licence = Join-Path $new $name
            if (Test-Path -LiteralPath $licence) { Copy-Item -LiteralPath $licence -Destination (Join-Path $app $name) -Force }
        }

        $says = & $target version
        if ($LASTEXITCODE -ne 0) { throw "The installed program does not start: $target" }
        Write-Output "Installed: $says"
        if (-not $NoPath) {
            if (Set-HydroXLPath -Folder $app) { Write-Output "Added $app to your PATH. Other windows that are open need to be opened again." }
        }
        Write-Output ''
        Write-Output 'Start with:'
        Write-Output '  hydroxl chat'
    } finally {
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Install-HydroXL @args
