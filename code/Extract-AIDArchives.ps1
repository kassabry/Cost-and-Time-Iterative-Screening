<#
.SYNOPSIS
    Extracts AID pipeline tar.gz archives into a structured output directory.

.PARAMETER SourceDir
    Folder containing the .tar.gz files (e.g., AID_881_2089134_0_bandit.tar.gz)

.PARAMETER OutputDir
    Root folder where the structured tree will be created.

.EXAMPLE
    .\Extract-AIDArchives.ps1 -SourceDir "C:\archives" -OutputDir "C:\results"
#>

param(
    [Parameter(Mandatory)]
    [string]$SourceDir,

    [Parameter(Mandatory)]
    [string]$OutputDir
)

# Validate tar is available (built-in on Windows 10 1803+)
if (-not (Get-Command tar -ErrorAction SilentlyContinue)) {
    Write-Error "tar not found. Requires Windows 10 build 1803+ or Git for Windows in PATH."
    exit 1
}

$archives = Get-ChildItem -Path $SourceDir -Filter "*.tar.gz"

if ($archives.Count -eq 0) {
    Write-Warning "No .tar.gz files found in '$SourceDir'."
    exit 0
}

Write-Host "Found $($archives.Count) archive(s). Starting extraction...`n"

$successCount = 0
$failCount    = 0

foreach ($archive in $archives) {
    # ── Parse filename ──────────────────────────────────────────────────────────
    # Expected pattern: AID_{aid}_{seed}_{stage}_{method}.tar.gz
    if ($archive.Name -notmatch '^AID_(\d+)_(\d+)_(\d+)_(.+?)\.tar\.gz$') {
        Write-Warning "Skipping '$($archive.Name)' — filename does not match expected pattern."
        $failCount++
        continue
    }

    $aid    = $Matches[1]   # e.g. 881
    $seed   = $Matches[2]   # e.g. 2089134
    # $stage= $Matches[3]   # e.g. 0  (captured but not needed for the tree)
    $method = $Matches[4]   # e.g. bandit

    # ── Build target path ───────────────────────────────────────────────────────
    # OutputDir\AID_{aid}\AID_{aid}_{seed}\{method}\
    $targetDir = Join-Path $OutputDir "AID_$aid" | Join-Path -ChildPath "AID_${aid}_${seed}" | Join-Path -ChildPath $method

    # ── Extract to a temp staging area ─────────────────────────────────────────
    $tempStage = Join-Path ([System.IO.Path]::GetTempPath()) ("aid_extract_" + [System.IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory -Path $tempStage -Force | Out-Null

    try {
        Write-Host "[$($archive.Name)]"
        Write-Host "  Extracting to temp: $tempStage"

        $tarResult = tar -xzf $archive.FullName -C $tempStage 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "tar exited with code $LASTEXITCODE`: $tarResult"
        }

        # Inside the tar the layout is:
        #   AID_{aid}_{seed}_{stage}_{method}/
        #   AID_{aid}_{seed}_{stage}_{method}/{method}/   <── we want this subtree
        $innerMethodDir = Join-Path $tempStage ($archive.BaseName.Replace('.tar','')) | Join-Path -ChildPath $method

        if (-not (Test-Path $innerMethodDir)) {
            # Fallback: search one level deep for a matching method subfolder
            $innerMethodDir = Get-ChildItem -Path $tempStage -Recurse -Directory -Filter $method |
                              Select-Object -First 1 -ExpandProperty FullName

            if (-not $innerMethodDir) {
                throw "Could not locate '$method' subfolder inside archive."
            }
        }

        # ── Move contents into final target ────────────────────────────────────
        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null

        Get-ChildItem -Path $innerMethodDir | Move-Item -Destination $targetDir -Force

        Write-Host "  -> $targetDir"
        Write-Host "  OK`n"
        $successCount++

    } catch {
        Write-Warning "  FAILED: $_`n"
        $failCount++

    } finally {
        Remove-Item -Path $tempStage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# ── Summary ─────────────────────────────────────────────────────────────────────
Write-Host "─────────────────────────────────────"
Write-Host "Done.  Success: $successCount   Failed/Skipped: $failCount"
Write-Host "Output root: $OutputDir"