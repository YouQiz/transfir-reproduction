# A/B algorithm-improvement experiment on ICEWS14 (emerging-entity tracking).
#
#   A  TRANSFIR_BIAS_TRAIN=1  train-time logit adjustment against the model's own
#                             EMA per-entity score bias (PATCH 11)
#   B  TRANSFIR_COLD_MASK=1   cold-start simulation: blank the interaction chain of
#                             a random fraction of training queries (PATCH 12)
#   C  baseline               0.1594 +/- 0.0034 raw emerging MRR (7 runs, 5 seeds)
#
# Everything else is the *released* configuration:
#   TRANSFIR_DECAY unset -> no staleness decay (152 params)
#   VQ_EMA_EVAL=1        -> codebook EMA updates during eval, as released
#
# Usage:  run_ab.ps1 -Variant A -Seeds 42
#         run_ab.ps1 -Variant B -Seeds 42,1,2
param(
    [Parameter(Mandatory = $true)][ValidateSet('A', 'A2', 'B', 'Btrunc', 'F', 'Frev')][string]$Variant,
    [string]$Seeds = '42',
    [int]$Epochs = 200
)
# NB: `powershell -File ... -Seeds 1,2` hands over the STRING "1,2";
# [int[]] then parses that as the single integer 12 (this actually happened and
# silently ran seed 12 instead of seeds 1 and 2).  Split it by hand.
$seedList = @($Seeds -split '[,; ]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
if ($seedList.Count -eq 0) { throw "no seed parsed from '$Seeds'" }
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8  = '1'
$env:VQ_EMA_EVAL = '1'
Remove-Item Env:TRANSFIR_DECAY -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_BIAS_TRAIN -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_BIAS_PRIOR -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_COLD_MASK -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_COLD_MODE -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_VQ_RESTART -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFIR_ONTO_CODEBOOK -ErrorAction SilentlyContinue
if ($Variant -eq 'A') {
    # A as originally specified: EMA self-reference. Measured to diverge (see log 26).
    $env:TRANSFIR_BIAS_TRAIN = '1'
    $env:TRANSFIR_BIAS_ALPHA = '0.5'
    $env:TRANSFIR_BIAS_BETA  = '0.05'
} elseif ($Variant -eq 'A2') {
    # A2: fixed training-split prior, standardised; no feedback loop.
    $env:TRANSFIR_BIAS_PRIOR = '1'
    $env:TRANSFIR_BIAS_TAU   = '0.5'
} elseif ($Variant -eq 'Btrunc') {
    # control: truncate instead of blank -> is B cold-start training or dropout?
    $env:TRANSFIR_COLD_MASK = '1'
    $env:TRANSFIR_COLD_MODE = 'trunc'
    $env:TRANSFIR_COLD_P    = '0.15'
} elseif ($Variant -eq 'F') {
    # F: both defects found by the mechanism probe -- dead-code revival (PATCH 16) and
    # the codeword-as-prototype indexing fix (PATCH 16b).
    $env:TRANSFIR_VQ_RESTART    = '1'
    $env:TRANSFIR_ONTO_CODEBOOK = '1'
} elseif ($Variant -eq 'Frev') {
    # Frev: revival only, indexing defect still present -> attribution control for F.
    $env:TRANSFIR_VQ_RESTART = '1'
} else {
    $env:TRANSFIR_COLD_MASK = '1'
    $env:TRANSFIR_COLD_P    = '0.15'
}

$root = 'D:\deepseek-harness\default-workspace\repro'
$repo = Join-Path $root 'zhaodazhuang2333-TransFIR-0ccc729'
$py   = Join-Path $root '.venv\Scripts\python.exe'
$manifest = Join-Path $root ('ab_manifest_{0}.json' -f $Variant)
# MERGE, do not overwrite: a second invocation with different seeds used to replace
# the whole manifest, which silently dropped earlier runs from every downstream table.
$records = @()
if (Test-Path $manifest) {
    $records = @(Get-Content $manifest -Raw | ConvertFrom-Json)
}

powercfg /change standby-timeout-ac 0 | Out-Null
Set-Location $repo

foreach ($seed in $seedList) {
    $tag    = 'v{0}_seed{1}' -f $Variant, $seed
    $before = @(Get-ChildItem (Join-Path $repo 'results') -Directory | ForEach-Object Name)
    $log    = Join-Path $root ('run_ab_{0}.log' -f $tag)
    $errlog = Join-Path $root ('run_ab_{0}.err.log' -f $tag)
    $t0     = Get-Date
    Write-Host ('[{0}] START {1}' -f $t0.ToString('HH:mm:ss'), $tag)

    $argList = @('main.py', '--dataset', 'ICEWS14', '--max_length', '30',
                 '--num_layers', '3', '--hidden_dim', '768', '--num_code', '50',
                 '--epochs', $Epochs, '--seed', $seed)
    $cmdline = '"' + $py + '" ' + ($argList -join ' ') + ' > "' + $log + '" 2> "' + $errlog + '"'
    & cmd.exe /c $cmdline
    $code = $LASTEXITCODE

    $after = @(Get-ChildItem (Join-Path $repo 'results') -Directory | ForEach-Object Name)
    $new   = @($after | Where-Object { $before -notcontains $_ })
    $records = @($records | Where-Object { $_.tag -ne $tag })
    $records += [pscustomobject]@{
        tag     = $tag
        variant = $Variant
        seed    = $seed
        exit    = $code
        dir     = ($new -join ';')
        start   = $t0.ToString('yyyy-MM-dd HH:mm:ss')
        end     = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
        minutes = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    }
    $records | ConvertTo-Json -Depth 4 | Set-Content -Path $manifest -Encoding utf8
    Write-Host ('[{0}] DONE {1} exit={2} minutes={3} dir={4}' -f (Get-Date).ToString('HH:mm:ss'),
        $tag, $code, $records[-1].minutes, ($new -join ';'))
    if ($code -ne 0) {
        Write-Host '--- last 15 stderr lines ---'
        Get-Content $errlog -Tail 15
    }
}

powercfg /change standby-timeout-ac 15 | Out-Null
Write-Host ('ALL {0} RUNS FINISHED' -f $Variant)
$records | Format-Table -AutoSize
