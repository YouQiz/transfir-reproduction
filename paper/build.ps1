# Compile paper/main.tex twice (references need two passes) and report the first errors.
#
#   .\build.ps1                 # compile main.tex in this directory
#   .\build.ps1 -Clean          # remove aux files first
#   .\build.ps1 -Main main.tex
#
# Requires pdflatex on PATH (MiKTeX or TeX Live).  If it is missing, this script
# prints the winget command instead of failing silently.
param(
    [string]$Main = 'main.tex',
    [switch]$Clean
)

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'

$tex = Get-Command pdflatex -ErrorAction SilentlyContinue
if (-not $tex) {
    Write-Host 'pdflatex not found on PATH.' -ForegroundColor Yellow
    Write-Host 'Install one of:'
    Write-Host '  winget install MiKTeX.MiKTeX'
    Write-Host '  winget install TinyTeX.TinyTeX'
    Write-Host 'then reopen the shell (PATH changes on install).'
    exit 1
}

Set-Location $PSScriptRoot
$base = [System.IO.Path]::GetFileNameWithoutExtension($Main)

if ($Clean) {
    Remove-Item "$base.aux", "$base.log", "$base.out", "$base.toc", "$base.pdf" -ErrorAction SilentlyContinue
}

for ($pass = 1; $pass -le 2; $pass++) {
    $log = "build_pass$pass.log"
    & pdflatex -interaction=nonstopmode -file-line-error $Main *> $log
    $code = $LASTEXITCODE
    Write-Host ("pass {0}: exit={1}" -f $pass, $code)

    if ($code -ne 0) {
        Write-Host '--- first errors ---' -ForegroundColor Yellow
        Select-String -Path $log -Pattern '^(\.\/)?[^:]+:\d+: |^! ' |
            Select-Object -First 15 | ForEach-Object { $_.Line }
        Write-Host "full log: $log"
        exit $code
    }
}

$pdf = Join-Path $PSScriptRoot "$base.pdf"
if (Test-Path $pdf) {
    $f = Get-Item $pdf
    Write-Host ("built {0}  {1:N0} KB  {2}" -f $f.Name, ($f.Length / 1KB), $f.LastWriteTime)
    Write-Host '--- warnings worth reading (overfull boxes, undefined refs) ---' -ForegroundColor Yellow
    Select-String -Path "build_pass2.log" -Pattern 'Overfull \\hbox|undefined|Citation .* undefined' |
        Select-Object -First 12 | ForEach-Object { $_.Line.Trim() }
} else {
    Write-Host 'no PDF produced' -ForegroundColor Red
    exit 1
}
