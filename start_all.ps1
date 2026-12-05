<#
.SYNOPSIS
    Starts or stops all three Student Project Proposal Evaluator services with health checks.
.EXAMPLE
    .\start_all.ps1          # Start A2A Server (:8001), Orchestrator (:8000), and Streamlit UI (:8501)
    .\start_all.ps1 -Stop    # Stop all services running on ports 8001, 8000, and 8501
#>
param(
    [switch]$Stop
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
$Ports = @(8001, 8000, 8501)

# Prefer PowerShell 7 (pwsh) if installed; fall back to Windows PowerShell
$ShellExe = if (Get-Command pwsh -ErrorAction SilentlyContinue) { "pwsh" } else { "powershell" }

function Stop-ServicePorts {
    Write-Host "Stopping services on ports $($Ports -join ', ')..." -ForegroundColor Cyan
    foreach ($Port in $Ports) {
        $Connections = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        if ($Connections) {
            $Pids = $Connections | Select-Object -ExpandProperty OwningProcess -Unique
            foreach ($ProcId in $Pids) {
                try {
                    $Proc = Get-Process -Id $ProcId -ErrorAction Stop
                    Stop-Process -Id $ProcId -Force -ErrorAction Stop
                    Write-Host "  [Port $Port] Terminated $($Proc.ProcessName) (PID $ProcId)" -ForegroundColor Green
                } catch {
                    Write-Host "  [Port $Port] Could not stop PID $ProcId : $_" -ForegroundColor Yellow
                }
            }
        } else {
            Write-Host "  [Port $Port] No active listener" -ForegroundColor DarkGray
        }
    }
}

if ($Stop) {
    Stop-ServicePorts
    exit 0
}

# 1. Pre-flight environment checks
if (-not (Test-Path $VenvActivate)) {
    Write-Host "ERROR: Virtual environment not found at '$VenvActivate'." -ForegroundColor Red
    Write-Host "Run: python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    Write-Host "WARNING: '.env' file not found. Copy '.env.example' to '.env' and configure your LLM credentials." -ForegroundColor Yellow
}

foreach ($Port in $Ports) {
    $InUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($InUse) {
        Write-Host "ERROR: Port $Port is already in use (PID $($InUse[0].OwningProcess)). Run '.\start_all.ps1 -Stop' first." -ForegroundColor Red
        exit 1
    }
}

function Start-ServiceWindow {
    param(
        [string]$WindowTitle,
        [string]$RunCommand
    )
    $EncodedCmd = "Set-Location '$ProjectRoot'; `$Host.UI.RawUI.WindowTitle = '$WindowTitle'; & '$VenvActivate'; $RunCommand"
    Start-Process -FilePath $ShellExe -ArgumentList @("-NoExit", "-Command", $EncodedCmd) | Out-Null
}

function Wait-ForHealth {
    param(
        [string]$ServiceName,
        [string]$HealthUrl,
        [int]$TimeoutSeconds = 35
    )
    Write-Host "Waiting for $ServiceName ($HealthUrl)" -ForegroundColor Yellow -NoNewline
    $Deadline = (Get-Date).AddSeconds($TimeoutSeconds)

    while ((Get-Date) -lt $Deadline) {
        try {
            $Response = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
            if ($Response.StatusCode -ge 200 -and $Response.StatusCode -lt 300) {
                Write-Host " [HEALTHY]" -ForegroundColor Green
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 800
            Write-Host "." -ForegroundColor DarkGray -NoNewline
        }
    }

    Write-Host " [FAILED - TIMEOUT]" -ForegroundColor Red
    return $false
}

Write-Host "=== Launching Student Project Proposal Evaluator (MAS + RAG) ===" -ForegroundColor Cyan

# 2. Launch Process 1: Standalone A2A Budget Specialist Server (Port 8001)
Start-ServiceWindow -WindowTitle "1. A2A Budget Server (:8001)" -RunCommand "python -m src.a2a_budget_server.server"
if (-not (Wait-ForHealth -ServiceName "A2A Budget Server" -HealthUrl "http://127.0.0.1:8001/.well-known/agent.json")) {
    Write-Host "Aborting startup because A2A Budget Server failed health check." -ForegroundColor Red
    exit 1
}

# 3. Launch Process 2: FastAPI Orchestrator + LangGraph + CrewAI (Port 8000)
Start-ServiceWindow -WindowTitle "2. Proposal Orchestrator (:8000)" -RunCommand "python -m src.api.main"
if (-not (Wait-ForHealth -ServiceName "FastAPI Orchestrator" -HealthUrl "http://127.0.0.1:8000/openapi.json")) {
    Write-Host "Aborting startup because FastAPI Orchestrator failed health check." -ForegroundColor Red
    exit 1
}

# 4. Launch Process 3: Streamlit Faculty Mentor HITL Console (Port 8501)
Start-ServiceWindow -WindowTitle "3. Mentor HITL Console (:8501)" -RunCommand "streamlit run app/streamlit_app.py --server.port 8501 --server.headless true"
if (-not (Wait-ForHealth -ServiceName "Streamlit UI" -HealthUrl "http://127.0.0.1:8501/_stcore/health")) {
    Write-Host "WARNING: Streamlit UI did not respond within timeout; check its terminal window." -ForegroundColor Yellow
}

Write-Host "`nAll services are up and verified:" -ForegroundColor Green
Write-Host "  - A2A Agent Card : http://127.0.0.1:8001/.well-known/agent.json"
Write-Host "  - Orchestrator API: http://127.0.0.1:8000/docs"
Write-Host "  - Mentor Console  : http://127.0.0.1:8501"
Write-Host "`nRun '.\start_all.ps1 -Stop' when finished to shut down all three servers." -ForegroundColor Cyan