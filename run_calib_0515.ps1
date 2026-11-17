# Validation-fitted conditional calibration on ICEWS05-15, seeds 1 and 2.
#
# Why: the paper's transfer sub-section currently rests on one seed.  The claim
# "on ICEWS05-15 the calibrated released model beats the retrained one on the
# emerging subset" (alpha=0.25 -> 0.2203 vs B's 0.2167) is a single-seed
# observation.  B's own emerging deltas are now known on three seeds
# (+0.0042 / +0.0015 / +0.0031); this script supplies the matching calibrated
# numbers for the released checkpoints so the comparison can be made paired.
#
# Checkpoints are the released-architecture reruns (2026-11-07), the same ones
# eval_0515_seed<N>_released.json was produced from.
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
Remove-Item Env:VQ_EMA_EVAL -ErrorAction SilentlyContinue

$root = 'D:\deepseek-harness\default-workspace\repro'
$repo = Join-Path $root 'zhaodazhuang2333-TransFIR-0ccc729'
$py   = Join-Path $root '.venv\Scripts\python.exe'
$stem = 'ICEWS05-15_s30_L10_d1024_l3_c30'
Set-Location $repo

$runs = @(
    @{ seed = 1; dir = '2026-11-07_12-58-31_ICEWS05-15_s30_L10_d1024_l3_c30' },
    @{ seed = 2; dir = '2026-11-07_20-09-42_ICEWS05-15_s30_L10_d1024_l3_c30' }
)

foreach ($r in $runs) {
    $tag   = 'calib_ic0515_seed{0}' -f $r.seed
    $model = "results\$($r.dir)\model_$stem`_seed_$($r.seed).pth"
    $emb   = "results\$($r.dir)\embedding_$stem`_seed_$($r.seed).pth"
    if (-not (Test-Path $model)) { Write-Host "missing $model"; continue }
    $out = Join-Path $root ($tag + '.json')
    $log = Join-Path $root ($tag + '.log')
    $a = @('hubness_calib.py', '--dataset', 'ICEWS05-15', '--split_ratio', '30',
           '--max_length', '10', '--num_layers', '3', '--hidden_dim', '1024',
           '--num_code', '30', '--seed', $r.seed,
           '--ckpt_model', $model, '--ckpt_embedding', $emb, '--out', $out)
    $line = '"' + $py + '" ' + ($a -join ' ') + ' > "' + $log + '" 2>&1'
    $t0 = Get-Date
    Write-Host ('[{0}] START {1}' -f $t0.ToString('HH:mm:ss'), $tag)
    & cmd.exe /c $line
    Write-Host ('[{0}] DONE  {1} exit={2} minutes={3}' -f (Get-Date).ToString('HH:mm:ss'),
        $tag, $LASTEXITCODE, [math]::Round(((Get-Date) - $t0).TotalMinutes, 1))
}
Write-Host 'IC05-15 CALIBRATION FINISHED'
