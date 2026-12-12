param([Parameter(Mandatory=$true)][string]$ModelPath)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.git')) { throw 'Run from project root' }
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Existing .venv not found' }
$source = (Resolve-Path -LiteralPath $ModelPath).Path
& $python -c "import sys; from member5_v6 import load_model; load_model(sys.argv[1]); print('Model schema OK')" $source
if ($LASTEXITCODE -ne 0) { throw 'Invalid model' }
$dest = Join-Path $PSScriptRoot 'models\member5\normal_model.npz'
# Local Git exclusion, not a change to the team's tracked .gitignore.
$exclude = git rev-parse --git-path info/exclude
if ($LASTEXITCODE -ne 0) { throw 'Cannot find Git exclude file' }
$rule = '/models/member5/*.npz'
if (-not (Test-Path -LiteralPath $exclude)) { New-Item -ItemType File -Path $exclude -Force | Out-Null }
if (-not (Select-String -LiteralPath $exclude -Pattern ('^' + [regex]::Escape($rule) + '$') -Quiet)) { Add-Content -LiteralPath $exclude -Value "`n$rule" -Encoding ASCII }
if (-not (git check-ignore -- 'models/member5/normal_model.npz')) { throw 'Model path not ignored; check whether it is already tracked' }
New-Item -ItemType Directory -Path (Split-Path -Parent $dest) -Force | Out-Null
if ($source -ne $dest) { Copy-Item -LiteralPath $source -Destination $dest -Force }
$hash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
if ($hash -ne (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash) { throw 'SHA256 mismatch' }
$env:SMARTPART_V6_MODEL = $dest
Write-Host "Model copied and verified. SHA256: $hash"
Write-Host 'Start: .\.venv\Scripts\python.exe run_member5.py'
