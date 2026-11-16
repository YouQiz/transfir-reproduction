# B (blank 15% of training chains) on ICEWS05-15 -- the external-validity check.
#
# The repair result is currently ICEWS14-only.  ICEWS05-15 is the dataset where the
# reproduction succeeds (0.2172 vs the paper's 0.2204), so it is the honest place to ask
# whether B does anything outside ICEWS14.  Released hyper-parameters for this dataset:
#   max_length 10, hidden 1024, num_code 30
# Cost: ~7 h per seed on this card (268,454 test queries, ~370 epochs of data).
param(
    [string]$Seeds = '42',
    [string]$Variant = 'B'
)
$seedList = @($Seeds -split '[,; ]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8  = '1'
$env:VQ_EMA_EVAL = '1'
Remove-Item Env:TRANSFIR_DECAY -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_BIAS_TRAIN -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_BIAS_PRIOR -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_COLD_MASK -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_COLD_MODE -ErrorAction SilentlyContinue
if ($Variant -eq 'Btrunc') {
    $env:TRANSFIR_COLD_MASK = '1'
    $env:TRANSFIR_COLD_MODE = 'trunc'
} elseif ($Variant -eq 'B') {
    $env:TRANSFIR_COLD_MASK = '1'
}
$env:TRANSFIR_COLD_P = '0.15'

$root = 'D:\deepseek-harness\default-workspace\repro'
$repo = Join-Path $root 'zhaodazhuang2333-TransFIR-0ccc729'
$py   = Join-Path $root '.venv\Scripts\python.exe'
$manifest = Join-Path $root ('ab_manifest_0515_{0}.json' -f $Variant)
$records = @()
if (Test-Path $manifest) { $records = @(Get-Content $manifest -Raw | ConvertFrom-Json) }

powercfg /change standby-timeout-ac 0 | Out-Null
Set-Location $repo

foreach ($seed in $seedList) {
    $tag = 'v{0}_0515_seed{1}' -f $Variant, $seed
    $before = @(Get-ChildItem (Join-Path $repo 'results') -Directory | ForEach-Object Name)
    $log = Join-Path $root ('run_ab_{0}.log' -f $tag)
    $errlog = Join-Path $root ('run_ab_{0}.err.log' -f $tag)
    $t0 = Get-Date
    Write-Host ('[{0}] START {1}' -f $t0.ToString('HH:mm:ss'), $tag)

    $argList = @('main.py', '--dataset', 'ICEWS05-15', '--max_length', '10',
                 '--num_layers', '3', '--hidden_dim', '1024', '--num_code', '30',
                 '--epochs', '200', '--seed', $seed)
    $cmdline = '"' + $py + '" ' + ($argList -join ' ') + ' > "' + $log + '" 2> "' + $errlog + '"'
    & cmd.exe /c $cmdline
    $code = $LASTEXITCODE

    $after = @(Get-ChildItem (Join-Path $repo 'results') -Directory | ForEach-Object Name)
    $new = @($after | Where-Object { $before -notcontains $_ })
    $records = @($records | Where-Object { $_.tag -ne $tag })
    $records += [pscustomobject]@{
        tag = $tag; variant = $Variant; seed = $seed; exit = $code
        dir = ($new -join ';'); start = $t0.ToString('yyyy-MM-dd HH:mm:ss')
        end = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
        minutes = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    }
    $records | ConvertTo-Json -Depth 4 | Set-Content -Path $manifest -Encoding utf8
    Write-Host ('[{0}] DONE {1} exit={2} minutes={3} dir={4}' -f (Get-Date).ToString('HH:mm:ss'),
        $tag, $code, $records[-1].minutes, ($new -join ';'))
    if ($code -ne 0) { Get-Content $errlog -Tail 15 }
}

powercfg /change standby-timeout-ac 15 | Out-Null
Write-Host 'IC05-15 RUNS FINISHED'
$records | Format-Table -AutoSize
