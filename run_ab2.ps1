# Remaining runs after B/seed42 came out positive.
#   A2 seed 42      stable variant of A (fixed prior, PATCH 11b)
#   B  seeds 1,2    so the winner has 3 seeds like the baseline population
# Strictly sequential: one run holds ~4.2 GB of the 8 GB card.
$ErrorActionPreference = 'Continue'
$root = 'D:\deepseek-harness\default-workspace\repro'
$script = Join-Path $root 'run_ab.ps1'

powercfg /change standby-timeout-ac 0 | Out-Null
$steps = @(
    @{ v = 'A2'; s = '42' },
    @{ v = 'B';  s = '1,2' }
)
foreach ($st in $steps) {
    Write-Host ('=== {0} seeds {1} ===' -f $st.v, $st.s)
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script -Variant $st.v -Seeds $st.s
    Write-Host ('=== {0} exit={1} ===' -f $st.v, $LASTEXITCODE)
}
powercfg /change standby-timeout-ac 15 | Out-Null
Write-Host 'AB2 ALL FINISHED'
