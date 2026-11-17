# Same calibration pass, but on the retrained (B) checkpoints of ICEWS05-15.
#
# Two questions:
#   1. does alpha=0.00 replicate?  At seed 42 the correction found nothing to remove
#      on B, i.e. the retrained model had already absorbed the bias it exploits.
#   2. running B through *this* evaluator gives evaluator-consistent absolutes, so
#      the "calibrated released vs retrained" comparison can be made without mixing
#      two rankers (they differ by ~0.0005 through tie handling).
#
# ~5.5 min per seed.
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
Remove-Item Env:VQ_EMA_EVAL -ErrorAction SilentlyContinue

$root = 'D:\deepseek-harness\default-workspace\repro'
$repo = Join-Path $root 'zhaodazhuang2333-TransFIR-0ccc729'
$py   = Join-Path $root '.venv\Scripts\python.exe'
$stem = 'ICEWS05-15_s30_L10_d1024_l3_c30'
Set-Location $repo

$runs = @(
    @{ seed = 1; dir = '2026-11-17_12-52-46_ICEWS05-15_s30_L10_d1024_l3_c30' },
    @{ seed = 2; dir = '2026-11-17_19-35-00_ICEWS05-15_s30_L10_d1024_l3_c30' }
)

foreach ($r in $runs) {
    $tag   = 'calib_ic0515_B_seed{0}' -f $r.seed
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
Write-Host 'IC05-15 B CALIBRATION FINISHED'
