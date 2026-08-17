$SourceDir = "D:\Gitter_Lab\discrete_bo\updated_pipeline_runs\total_budget\updated_tars\"
$OutputDir = "D:\Gitter_Lab\discrete_bo\updated_pipeline_runs\total_budget\"

$archives = Get-ChildItem -Path $SourceDir -Filter "*.tar.gz"
if ($archives.Count -eq 0) { Write-Warning "No .tar.gz files found."; return }
Write-Host "Found $($archives.Count) archive(s). Starting extraction...`n"
$successCount = 0; $failCount = 0; $skippedCount = 0
$failedArchives = @()

foreach ($archive in $archives) {
    if ($archive.Name -notmatch '^AID_(\d+)_(\d+)_(\d+)_(.+?)\.tar\.gz$') {
        Write-Warning "Skipping '$($archive.Name)' — filename does not match expected pattern."
        $failCount++; continue
    }

    # Capture immediately — $Matches can be clobbered by subsequent cmdlets
    $aid = $Matches[1]; $seed = $Matches[2]; $method = $Matches[4]
    $targetDir = Join-Path $OutputDir "AID_$aid" | Join-Path -ChildPath "AID_${aid}_${seed}" | Join-Path -ChildPath $method

    # Skip if already extracted and non-empty
    if ((Test-Path $targetDir) -and (Get-ChildItem -Path $targetDir -File | Select-Object -First 1)) {
        Write-Host "[SKIP] $($archive.Name) — target already populated"
        $skippedCount++; continue
    }

    $tempStage = Join-Path ([System.IO.Path]::GetTempPath()) ("aid_extract_" + [System.IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory -Path $tempStage -Force | Out-Null

    try {
        Write-Host "[EXTRACTING] $($archive.Name)"
        Write-Host "  method   : $method"
        Write-Host "  targetDir: $targetDir"

        $tarOutput = tar -xzf $archive.FullName -C $tempStage 2>&1
        $tarExit   = $LASTEXITCODE

        if ($tarExit -ne 0) {
            throw "tar exited $tarExit — $tarOutput"
        }

        # Show what was actually extracted for diagnosis
        $extractedItems = Get-ChildItem -Path $tempStage -Recurse | Select-Object -ExpandProperty FullName
        #Write-Host "  extracted : $($extractedItems -join ', ')"

        $innerMethodDir = Join-Path $tempStage ($archive.Name -replace '\.tar\.gz$','') | Join-Path -ChildPath $method

        if (-not (Test-Path $innerMethodDir)) {
            Write-Host "  [WARN] Primary path not found, falling back to recursive search..."
            $innerMethodDir = Get-ChildItem -Path $tempStage -Recurse -Directory |
                              Where-Object { $_.Name -eq $method } |
                              Select-Object -First 1 -ExpandProperty FullName
            if (-not $innerMethodDir) {
                throw "Could not locate '$method' subfolder. Temp contents: $($extractedItems -join '; ')"
            }
        }

        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
        Get-ChildItem -Path $innerMethodDir | Copy-Item -Destination $targetDir -Recurse -Force
        Write-Host "  -> OK`n"
        $successCount++

    } catch {
        Write-Warning "  FAILED: $_`n"
        $failedArchives += $archive.Name
        $failCount++
    } finally {
        Remove-Item -Path $tempStage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "─────────────────────────────────────"
Write-Host "Done.  Success: $successCount   Skipped: $skippedCount   Failed: $failCount"
if ($failedArchives.Count -gt 0) {
    Write-Host "`nFailed archives:"
    $failedArchives | ForEach-Object { Write-Host "  - $_" }
}
Write-Host "Output root: $OutputDir"

################################################################################

$OutputDir = "D:\Gitter_Lab\discrete_bo\updated_pipeline_runs\uniform_costs\"
$archivePath = "D:\Gitter_Lab\discrete_bo\updated_pipeline_runs\uniform_costs\tars\AID_1454_5087659_0_bandit.tar.gz"

$archive = Get-Item $archivePath
$archive.Name -match '^AID_(\d+)_(\d+)_(\d+)_(.+?)\.tar\.gz$' | Out-Null
$aid = $Matches[1]; $seed = $Matches[2]; $method = $Matches[4]

$targetDir = Join-Path $OutputDir "AID_$aid" | Join-Path -ChildPath "AID_${aid}_${seed}" | Join-Path -ChildPath $method
$tempStage = Join-Path ([System.IO.Path]::GetTempPath()) ("aid_extract_" + [System.IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $tempStage -Force | Out-Null

tar -xzf $archive.FullName -C $tempStage
$innerMethodDir = Join-Path $tempStage ($archive.Name -replace '\.tar\.gz$','') | Join-Path -ChildPath $method
New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
Get-ChildItem -Path $innerMethodDir | Move-Item -Destination $targetDir -Force
Remove-Item -Path $tempStage -Recurse -Force

Write-Host "Done -> $targetDir"

################################################################################

$SourceDir = "D:\Gitter_Lab\discrete_bo\updated_alien\tars\"
$OutputDir = "D:\Gitter_Lab\discrete_bo\updated_alien\"

$archives = Get-ChildItem -Path $SourceDir -Filter "*.tar.gz"
if ($archives.Count -eq 0) { Write-Warning "No .tar.gz files found."; return }
Write-Host "Found $($archives.Count) archive(s). Starting extraction...`n"
$successCount = 0; $failCount = 0

foreach ($archive in $archives) {
    if ($archive.Name -notmatch '^AID_(\d+)_(\d+)\.tar\.gz$') {
        Write-Warning "Skipping '$($archive.Name)' — filename does not match expected pattern."
        $failCount++; continue
    }
    $aid = $Matches[1]; $seed = $Matches[2]

    $targetDir = Join-Path $OutputDir "AID_$aid" | Join-Path -ChildPath "AID_${aid}_${seed}"
    New-Item -ItemType Directory -Path $targetDir -Force | Out-Null

    try {
        tar -xzf $archive.FullName -C $targetDir --strip-components=1
        if ($LASTEXITCODE -ne 0) { throw "tar exited with code $LASTEXITCODE" }
        Write-Host "  -> $targetDir`n"
        $successCount++
    } catch {
        Write-Warning "  FAILED: $_`n"; $failCount++
    }
}