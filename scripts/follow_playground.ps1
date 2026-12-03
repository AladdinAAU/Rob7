<# Hospital sim + Nav2 + Qwen person following + a web page where you steer the person.
   .\scripts\follow_playground.ps1 -BaseUrl https://<host>/v1 -ApiKey <key>      (or set QWEN_BASE_URL / QWEN_API_KEY first)
   Then open http://localhost:8088 . Ctrl+C stops it.  Needs the image rob7-sim:jazzy. #>
param([string]$BaseUrl = $env:QWEN_BASE_URL, [string]$ApiKey = $env:QWEN_API_KEY)
$root = Split-Path $PSScriptRoot -Parent
if ($BaseUrl) { $env:QWEN_BASE_URL = $BaseUrl }
if ($ApiKey) { $env:QWEN_API_KEY = $ApiKey }
docker compose -f "$root/docker/compose.yaml" -f "$root/docker/sim/docker-compose.follow.yaml" run --rm --service-ports --name rob7_sim sim
exit $LASTEXITCODE
