param([ValidateSet('cuda', 'cpu')][string]$Device = 'cuda')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'
}
uv sync --frozen --python 3.11 --extra eval --extra $Device --extra dev
if ($LASTEXITCODE -ne 0) { throw 'Environment installation failed' }
Write-Host 'Ready. Activate: .\.venv\Scripts\Activate.ps1'
Write-Host 'Or run directly: .\.venv\Scripts\llmbench.exe plan'
