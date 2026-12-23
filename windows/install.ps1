# Prvni instalace: stahne spoustec, vytvori ikonu na plose a program otevre.
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$root = if ($env:DRONEMAP_HOME) { $env:DRONEMAP_HOME } else { Join-Path $env:LOCALAPPDATA 'DroneMap' }
New-Item -ItemType Directory -Force $root | Out-Null
$launcher = Join-Path $root 'DroneMap.ps1'
Invoke-WebRequest -UseBasicParsing -OutFile $launcher -Uri 'https://raw.githubusercontent.com/Tomasraketak/DroneMap/HEAD/windows/DroneMap.ps1'
$env:DRONEMAP_ICON = '1'
& (Get-Process -Id $PID).Path -NoProfile -ExecutionPolicy Bypass -File $launcher
