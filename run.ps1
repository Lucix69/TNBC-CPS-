# run.ps1 - Run both server and client with a single command
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Starting WSI-MCP Server and Client" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Check if port 8000 is in use and kill it
$portInUse = Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue
if ($portInUse) {
    Write-Host "Port 8000 is already in use. Freeing it..." -ForegroundColor Yellow
    $portInUse | ForEach-Object { 
        Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue 
    }
    Start-Sleep -Seconds 2
}

# Activate virtual environment
Write-Host "`n[1/2] Starting FastAPI server..." -ForegroundColor Green
$env:Path = ".\venv\Scripts;$env:Path"

# Start server in background
$serverJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    .\venv\Scripts\Activate.ps1
    uvicorn server:app --host 0.0.0.0 --port 8000
}

# Wait for server to be ready
Write-Host "Waiting for server to start..." -ForegroundColor Yellow
$maxRetries = 30
$retryCount = 0
$serverReady = $false

while ($retryCount -lt $maxRetries -and -not $serverReady) {
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:8000/tools" -TimeoutSec 2 -ErrorAction Stop
        if ($response.StatusCode -eq 200) {
            Write-Host "✓ Server is ready!" -ForegroundColor Green
            $serverReady = $true
        }
    } catch {
        Start-Sleep -Seconds 1
        $retryCount++
        if ($retryCount % 5 -eq 0) {
            Write-Host "  Waiting... ($retryCount/$maxRetries)" -ForegroundColor Yellow
        }
    }
}

if (-not $serverReady) {
    Write-Host "ERROR: Server failed to start or is not responding" -ForegroundColor Red
    Stop-Job $serverJob
    Remove-Job $serverJob
    exit 1
}

# Run client
Write-Host "`n[2/2] Running client..." -ForegroundColor Cyan
Write-Host "------------------------------------------------------------" -ForegroundColor Cyan
try {
    python client.py
    $clientExitCode = $LASTEXITCODE
} catch {
    Write-Host "ERROR: Client failed to run" -ForegroundColor Red
    $clientExitCode = 1
} finally {
    # Clean up: stop server
    Write-Host "`n------------------------------------------------------------" -ForegroundColor Cyan
    Write-Host "Stopping server..." -ForegroundColor Yellow
    Stop-Job $serverJob
    Remove-Job $serverJob -Force
    Write-Host "Server stopped." -ForegroundColor Green
}

exit $clientExitCode

