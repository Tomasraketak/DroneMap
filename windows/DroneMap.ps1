# DroneMap - jedina ikona: nainstaluje, aktualizuje a otevre program.
# Zamerne bez diakritiky, Windows PowerShell 5.1 cte soubory bez BOM jako ANSI.
param([switch]$NoStart)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Repo = 'Tomasraketak/DroneMap'
$UvVersion = '0.11.32'
$Root = if ($env:DRONEMAP_HOME) { $env:DRONEMAP_HOME } else { Join-Path $env:LOCALAPPDATA 'DroneMap' }
$App = Join-Path $Root 'app'
$VersionFile = Join-Path $Root 'version.txt'
$ReadyFile = Join-Path $Root 'ready.txt'
$Venv = Join-Path $Root 'venv'
$Uv = Join-Path $Root 'uv\uv.exe'
$Url = 'http://127.0.0.1:8737'

function Say($text) { Write-Host "  $text" }

function Get-Text($path) {
    if (Test-Path $path) { (Get-Content $path -Raw).Trim() } else { '' }
}

function Get-LatestVersion {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 8 -Uri "https://api.github.com/repos/$Repo/commits/HEAD" `
            -Headers @{ Accept = 'application/vnd.github.sha'; 'User-Agent' = 'DroneMap' }
        $sha = if ($r.Content -is [byte[]]) { [Text.Encoding]::ASCII.GetString($r.Content) } else { $r.Content }
        if ($sha.Trim() -match '^[0-9a-f]{40}$') { return $sha.Trim() }
    } catch { }
    return ''
}

function Get-AppState {
    try { return Invoke-RestMethod -TimeoutSec 2 -Uri "$Url/api/state" } catch { return $null }
}

function Install-Version($sha) {
    $tmp = Join-Path $Root 'tmp'
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    New-Item -ItemType Directory -Force $tmp | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/$Repo/archive/$sha.zip" -OutFile (Join-Path $tmp 'app.zip')
    Expand-Archive (Join-Path $tmp 'app.zip') (Join-Path $tmp 'x') -Force
    $new = (Get-ChildItem (Join-Path $tmp 'x') -Directory | Select-Object -First 1).FullName
    if (-not (Test-Path (Join-Path $new 'pyproject.toml'))) { throw 'Stazena verze je neuplna.' }
    if (Test-Path $App) { Remove-Item $App -Recurse -Force }
    Move-Item $new $App
    # Aktualizuje i sama sebe; projevi se pri pristim spusteni.
    Copy-Item (Join-Path $App 'windows\DroneMap.ps1') (Join-Path $Root 'DroneMap.ps1') -Force
    Copy-Item (Join-Path $App 'windows\DroneMap.ico') (Join-Path $Root 'DroneMap.ico') -Force
    Set-Content -Path $VersionFile -Value $sha -Encoding Ascii
    Remove-Item $tmp -Recurse -Force
}

function Install-Uv {
    if (Test-Path $Uv) { return }
    Say 'Pripravuji Python (jen poprve)...'
    $zip = Join-Path $Root 'uv.zip'
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
    Invoke-WebRequest -UseBasicParsing -OutFile $zip `
        -Uri "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-$arch-pc-windows-msvc.zip"
    Expand-Archive $zip (Join-Path $Root 'uv') -Force
    Remove-Item $zip
}

function Sync-Packages($sha) {
    if ((Get-Text $ReadyFile) -eq $sha -and (Test-Path $Venv)) { return }
    Say 'Instaluji soucasti programu...'
    $env:UV_PROJECT_ENVIRONMENT = $Venv
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $Root 'python'
    $env:UV_CACHE_DIR = Join-Path $Root 'cache'
    $env:UV_PYTHON_PREFERENCE = 'only-managed'
    & $Uv sync --project $App --frozen --no-dev --python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'Instalace soucasti selhala. Zkontrolujte pripojeni k internetu a zkuste to znovu.' }
    Set-Content -Path $ReadyFile -Value $sha -Encoding Ascii
}

function New-DesktopIcon {
    $lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'DroneMap.lnk'
    $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
    $s.TargetPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $s.Arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $Root 'DroneMap.ps1') + '"'
    $s.WorkingDirectory = $Root
    $s.IconLocation = (Join-Path $Root 'DroneMap.ico') + ',0'
    $s.Description = 'Mapa z videa z dronu'
    $s.Save()
    Say "Ikona je na plose: $lnk"
}

try {
    Write-Host ''
    Write-Host '  VoltinoLabs DroneMap' -ForegroundColor Yellow
    New-Item -ItemType Directory -Force $Root | Out-Null
    $have = Get-Text $VersionFile
    $latest = Get-LatestVersion
    $state = Get-AppState

    if ($latest -and $latest -ne $have -and -not ($state -and $state.busy)) {
        if ($state) {
            # Bezici stara verze se musi pred vymenou souboru ukoncit.
            Invoke-RestMethod -Method Post -Uri "$Url/api/quit" -Headers @{ 'X-DroneMap' = '1' } | Out-Null
            Start-Sleep -Seconds 2
            $state = $null
        }
        Say $(if ($have) { 'Stahuji novou verzi...' } else { 'Stahuji program...' })
        try { Install-Version $latest }
        catch { if ($have -and (Test-Path $App)) { Say 'Aktualizace se nepovedla, spoustim stavajici verzi.' } else { throw } }
        $have = Get-Text $VersionFile
    }
    if (-not $have) { throw 'Program se nepodarilo stahnout. Zkontrolujte pripojeni k internetu.' }

    if ($env:DRONEMAP_ICON -eq '1') { New-DesktopIcon }
    if (-not $state) {
        Install-Uv
        Sync-Packages $have
    }
    if (-not $NoStart) {
        Say 'Oteviram...'
        $python = Join-Path $Venv 'Scripts\pythonw.exe'
        Start-Process $python -ArgumentList '-m', 'dronemap', '--version-label', $have.Substring(0, 7) -WorkingDirectory $App
        Start-Sleep -Seconds 1
    }
} catch {
    Write-Host ''
    Write-Host "  Chyba: $($_.Exception.Message)" -ForegroundColor Red
    if (-not $NoStart) { Read-Host '  Stisknete Enter' | Out-Null }
    exit 1
}
