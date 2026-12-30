<#
.SYNOPSIS
    Start (or stop) the call-analysis-pipeline API server on port 8010.

.DESCRIPTION
    Runs `uvicorn api:app --host 0.0.0.0 --port 8010` in the foreground of the
    current window, from the repo folder, with PYTHONIOENCODING=utf-8.

    Pre-checks before starting:
      - Refuses to start if anything already listens on port 8010 (prints PID and name).
      - Prints free memory and warns when commit headroom is below 6 GB.
      - Checks the Python interpreter can import uvicorn and fastapi.
      - Prints a memory report: RAM, commit, Windows' compressed memory and the 8
        apps holding the most commit. Informational only.

    In an interactive window with less than 2 GB of RAM available, or less than
    6 GB of commit free, it then waits for Enter so you can close apps first.

.PARAMETER LogFile
    Also append the server output, and the memory report, to
    output\server_8010.log (UTF-8). Both still appear live in the window.

.PARAMETER NoPause
    Never wait for Enter after the memory report. Use it for scripted or unattended
    starts that open their own window.

.PARAMETER Stop
    Stop the server listening on port 8010, but only if its command line shows it
    is this project's uvicorn (`uvicorn ... api:app`). Anything else is refused.

.EXAMPLE
    .\start_server.ps1
    .\start_server.ps1 -LogFile
    .\start_server.ps1 -NoPause
    .\start_server.ps1 -Stop
#>
[CmdletBinding()]
param(
    [switch]$LogFile,
    [switch]$Stop,
    [switch]$NoPause
)

$ErrorActionPreference = "Stop"

$Port = 8010
$RepoRoot = $PSScriptRoot

# Commit headroom (RAM + page file) below which a full job is at risk.
# Measured in KNOWN-ISSUES.md: a job's peak process commit is ~4.8 GB (Stage 3,
# Stage 2 batch size 16, files up to 28 minutes), and Stage 3 fails to load
# Whisper medium below ~3 GB free. Windows fails allocations on commit, not on
# physical RAM, so commit is what gets the warning; low physical RAM only triggers
# the pause below (this machine routinely runs jobs fine at ~1 GB available).
$MinFreeCommitGB = 6.0

# Available RAM below which an interactive start waits for Enter, so apps can be
# closed first. Jobs still run below it, but paging can slow them down.
$MinAvailRamGB = 2.0

# Global Python 3.12 is the interpreter this project's packages live in; a
# Python 3.11 on PATH can shadow it (see CLAUDE.md).
$Python312 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"

function Get-PortOwners {
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    foreach ($procId in @($conns | Select-Object -ExpandProperty OwningProcess -Unique)) {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -ErrorAction SilentlyContinue
        [pscustomobject]@{
            Id          = $procId
            Name        = if ($proc) { $proc.Name } else { "<unknown>" }
            CommandLine = if ($proc) { $proc.CommandLine } else { $null }
        }
    }
}

function Test-IsThisProjectUvicorn([string]$CommandLine) {
    if (-not $CommandLine) { return $false }
    return ($CommandLine -match '(?i)\buvicorn(\.exe)?\b') -and
           ($CommandLine -match '(^|\s|")api:app(\s|"|$)') -and
           ($CommandLine -match "--port[\s=]+$Port\b")
}

# Where memory stands, as lines to print plus the two numbers the pause checks.
# Uses nothing else in this file, so it can also be run on its own.
function Get-MemoryReport {
    $os = Get-CimInstance Win32_OperatingSystem    # values are in KB
    $availRamGB   = $os.FreePhysicalMemory / 1MB
    $freeCommitGB = $os.FreeVirtualMemory / 1MB
    $lines = @(
        "Memory report",
        ("  RAM:    {0:N1} GB total, {1:N1} GB available" -f ($os.TotalVisibleMemorySize / 1MB), $availRamGB),
        ("  Commit: {0:N1} GB limit, {1:N1} GB free" -f ($os.TotalVirtualMemorySize / 1MB), $freeCommitGB)
    )
    $processes = @(Get-Process)

    # Its working set is the compressed store; its private memory is tiny.
    $compressed = @($processes | Where-Object { $_.ProcessName -eq "Memory Compression" })
    if ($compressed.Count -gt 0) {
        $lines += "  Memory Compression: {0:N0} MB" -f (($compressed | Measure-Object WorkingSet64 -Sum).Sum / 1MB)
        $lines += "    Windows holds compressed pages from other apps here, so closing apps frees it indirectly."
    }

    $apps = $processes | Group-Object ProcessName | ForEach-Object {
        [pscustomobject]@{
            Name   = $_.Name
            Count  = $_.Count
            Commit = ($_.Group | Measure-Object PrivateMemorySize64 -Sum).Sum
            Ram    = ($_.Group | Measure-Object WorkingSet64 -Sum).Sum
        }
    } | Sort-Object Commit -Descending | Select-Object -First 8

    $row = "    {0,-30} {1,5} {2,10} {3,8}"
    $lines += "  Top 8 apps by private memory (commit), with working set (RAM):"
    $lines += $row -f "App", "Procs", "Commit GB", "RAM GB"
    foreach ($app in $apps) {
        $lines += $row -f $app.Name, $app.Count, ("{0:N2}" -f ($app.Commit / 1GB)), ("{0:N2}" -f ($app.Ram / 1GB))
    }

    [pscustomobject]@{ Lines = $lines; AvailRamGB = $availRamGB; FreeCommitGB = $freeCommitGB }
}

# True only when someone is there to press Enter. UserInteractive alone is not
# enough: it is also true with redirected input and under powershell -NonInteractive.
function Test-CanPrompt {
    if (-not [Environment]::UserInteractive) { return $false }
    if ([Console]::IsInputRedirected) { return $false }
    return -not ([Environment]::GetCommandLineArgs() -match '^[-/]noni')
}

# ---------------------------------------------------------------- -Stop
if ($Stop) {
    $owners = @(Get-PortOwners)
    if ($owners.Count -eq 0) {
        Write-Host "Nothing is listening on port $Port. Nothing to stop."
        exit 0
    }
    $refused = $false
    foreach ($o in $owners) {
        if (Test-IsThisProjectUvicorn $o.CommandLine) {
            Write-Host "Stopping PID $($o.Id) ($($o.Name)): $($o.CommandLine)"
            Stop-Process -Id $o.Id -Force
        } else {
            $cmd = if ($o.CommandLine) { $o.CommandLine } else { "<command line not readable>" }
            Write-Host "REFUSED: PID $($o.Id) ($($o.Name)) holds port $Port but is not this project's uvicorn." -ForegroundColor Red
            Write-Host "  Command line: $cmd"
            $refused = $true
        }
    }
    if ($refused) { exit 1 }

    # Confirm the port is actually released.
    $deadline = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $deadline -and @(Get-PortOwners).Count -gt 0) {
        Start-Sleep -Milliseconds 250
    }
    if (@(Get-PortOwners).Count -gt 0) {
        Write-Host "Port $Port is still in use after stopping. Check Task Manager." -ForegroundColor Red
        exit 1
    }
    Write-Host "Server stopped. Port $Port is free."
    exit 0
}

# ---------------------------------------------------------------- pre-checks
Set-Location -LiteralPath $RepoRoot
Write-Host "Repo:   $RepoRoot"

# 1. Port must be free.
$owners = @(Get-PortOwners)
if ($owners.Count -gt 0) {
    Write-Host "Port $Port is already in use. Not starting a second server." -ForegroundColor Red
    foreach ($o in $owners) {
        Write-Host "  PID $($o.Id) ($($o.Name))"
        if ($o.CommandLine) { Write-Host "  Command line: $($o.CommandLine)" }
    }
    Write-Host "If that is this project's server, stop it with: .\start_server.ps1 -Stop"
    exit 1
}

# 2. Memory.
$os = Get-CimInstance Win32_OperatingSystem
$freePhysGB   = $os.FreePhysicalMemory / 1MB    # values are in KB
$totalPhysGB  = $os.TotalVisibleMemorySize / 1MB
$freeCommitGB = $os.FreeVirtualMemory / 1MB
Write-Host ("Memory: {0:N1} GB of {1:N1} GB RAM available; {2:N1} GB commit headroom (RAM + page file)" -f `
    $freePhysGB, $totalPhysGB, $freeCommitGB)
if ($freeCommitGB -lt $MinFreeCommitGB) {
    Write-Host ("WARNING: commit headroom is below {0:N0} GB. A full job peaks at ~4.8 GB; Stage 2 or 3 may fail" -f $MinFreeCommitGB) -ForegroundColor Yellow
    Write-Host "         with MemoryError, CUDA out of memory or WinError 1455. Close other apps before running a job." -ForegroundColor Yellow
}

# 3. Interpreter.
$Python = if (Test-Path -LiteralPath $Python312) { $Python312 } else { "python" }
& $Python -c "import uvicorn, fastapi" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Python at '$Python' cannot import uvicorn/fastapi." -ForegroundColor Red
    Write-Host "Install with: pip install fastapi uvicorn python-multipart (see CLAUDE.md for the full install order)."
    exit 1
}
Write-Host "Python: $Python"

# 4. Memory report. Informational: whatever happens here, the server still starts.
$report = $null
try {
    $report = Get-MemoryReport
    $reportLines = $report.Lines
} catch {
    $reportLines = @("Memory report unavailable: " + ($_.Exception.Message -split "`r?`n")[0])
}
Write-Host ""
foreach ($line in $reportLines) { Write-Host $line }
Write-Host ""

# A failed report never pauses ($null would compare as low memory).
if ($report -and -not $NoPause -and
    ($report.AvailRamGB -lt $MinAvailRamGB -or $report.FreeCommitGB -lt $MinFreeCommitGB)) {
    try {
        if (Test-CanPrompt) {
            Write-Host "Close apps you don't need, then press Enter to start (Ctrl+C to cancel)" -ForegroundColor Yellow
            [void](Read-Host)
        }
    } catch {
        Write-Host "Could not wait for Enter. Starting anyway."
    }
}

# ---------------------------------------------------------------- start
$env:PYTHONIOENCODING = "utf-8"
$uvicornArgs = @("-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "$Port")

if (-not $LogFile) {
    Write-Host "Starting uvicorn on port $Port. Press Ctrl+C to stop."
    Write-Host ""
    & $Python @uvicornArgs
    exit $LASTEXITCODE
}

$logDir  = Join-Path $RepoRoot "output"
$logPath = Join-Path $logDir "server_$Port.log"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Piped stdout is block-buffered in Python; unbuffer it so the window and the log
# stay live. Decode the child's UTF-8 output as UTF-8 rather than the OEM codepage.
$env:PYTHONUNBUFFERED = "1"
$prevOutputEncoding = [Console]::OutputEncoding
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false

$writer = New-Object System.IO.StreamWriter($logPath, $true, (New-Object System.Text.UTF8Encoding $false))
$writer.AutoFlush = $true
$writer.WriteLine("===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start_server.ps1: uvicorn api:app --port $Port =====")
foreach ($line in $reportLines) { $writer.WriteLine($line) }

Write-Host "Starting uvicorn on port $Port, logging to $logPath. Press Ctrl+C to stop."
Write-Host ""
try {
    # uvicorn logs to stderr; with "Stop" the first stderr line would abort the pipeline.
    $ErrorActionPreference = "Continue"
    & $Python @uvicornArgs 2>&1 | ForEach-Object {
        $line = if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { "$_" }
        Write-Host $line
        $writer.WriteLine($line)
    }
    $exitCode = $LASTEXITCODE
} finally {
    $writer.WriteLine("===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') server exited =====")
    $writer.Dispose()
    [Console]::OutputEncoding = $prevOutputEncoding
}
exit $exitCode
