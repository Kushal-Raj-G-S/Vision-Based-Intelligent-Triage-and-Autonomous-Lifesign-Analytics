# Demo day: one command. Stops old VITAL windows, starts all three parts fresh, waits for each, checks the camera, fills the queue, opens the pages.
#   powershell -ExecutionPolicy Bypass -File "tools\start_demo.ps1"            (-KeepQueue leaves the queue as it is, -NoPages opens nothing)
param([switch]$KeepQueue, [switch]$NoPages)
$r = Split-Path $PSScriptRoot -Parent; $bad = 0
function Say($ok, $text) { if ($ok) { Write-Host "  OK    $text" -ForegroundColor Green } else { Write-Host "  PROBLEM  $text" -ForegroundColor Red; $script:bad++ } }
function Get-Page($u, $t = 5) { try { Invoke-RestMethod $u -TimeoutSec $t } catch { $null } }
$now = Get-Page 'http://localhost:5002/status' 3
if ($now -and $now.is_live) { Write-Host 'A scan is running. Finish it first, then run this again.' -ForegroundColor Red; exit 1 }
Write-Host 'Stopping old VITAL windows...'
$old = 'app\.py|stt_server|npm run dev|npm-cli|next dev|next\\dist|title VITAL'
Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|node|cmd)' -and $_.CommandLine -match $old } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 6      # the old backend needs a moment to let go of the webcam
Write-Host 'Starting...'
$parts = @(@('VITAL backend', $r, 'venv\Scripts\python.exe app.py'), @('VITAL speech', $r, 'tools\gpu_lab\venv\Scripts\python.exe tools\gpu_lab\stt_server.py'), @('VITAL dashboard', "$r\frontend", 'npm run dev'))
foreach ($p in $parts) { Start-Process cmd -ArgumentList "/k title $($p[0]) && $($p[2])" -WorkingDirectory $p[1] -WindowStyle Minimized }
$t = Get-Date; $s = $v = $k = $null
while (((Get-Date) - $t).TotalSeconds -lt 120 -and -not ($s -and $v -and $k)) {
  Start-Sleep 2
  if (-not $s) { $s = Get-Page 'http://localhost:5002/status' 3 }
  if (-not $v) { $v = Get-Page 'http://localhost:5003/health' 3 }
  if (-not $k) { try { $k = (Invoke-WebRequest 'http://localhost:3000/kiosk' -UseBasicParsing -TimeoutSec 15).StatusCode } catch { } }
}
Say ([bool]$s) 'backend'; Say ([bool]$v) 'voice'
if ($v) { Say ($v.device -eq 'cuda') "voice uses the NVIDIA card (now: $($v.device)). If not: turn the card on and run this again" }
Say ([bool]$k) 'kiosk page'
$c = Get-Page 'http://localhost:5002/api/cameras' 30; Say ([bool]($c -and @($c.cameras).Count)) "webcam $(if ($c -and @($c.cameras).Count) { $c.cameras[0].label })"
if (-not $KeepQueue) { & "$r\venv\Scripts\python.exe" "$r\tools\demo_queue.py" start | Out-Null }
$q = Get-Page 'http://localhost:5002/api/waiting_room' 30; Say ([bool]($q -and $q.success)) "database and queue ($($q.count) patients waiting)"
foreach ($u in 'http://localhost:3000/', 'http://localhost:3000/queue') { try { Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 60 | Out-Null } catch { Say $false $u } }
if ($bad) { Write-Host "`n$bad problem(s) above. Run this command once more." -ForegroundColor Red } else {
  Write-Host "`nREADY. Refresh any VITAL page that was already open (Ctrl+F5)." -ForegroundColor Green
  if (-not $NoPages) { foreach ($u in 'kiosk', '', 'queue') { Start-Process "http://localhost:3000/$u" } }
}
