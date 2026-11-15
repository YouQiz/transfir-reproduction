# Remaining A/B runs, strictly sequential (8 GB card: one run holds ~4.2 GB).
#   A seeds 1,2      (seed 42 launched separately, already evaluated)
#   B seeds 42,1,2
# Each step is a separate `run_ab.ps1` invocation so a crash in one variant does not
# take the others with it; the loop continues on non-zero exit and reports at the end.
$ErrorActionPreference = 'Continue'
$root = 'D:\deepseek-harness\default-workspace\repro'
$script = Join-Path $root 'run_ab.ps1'

powercfg /change standby-timeout-ac 0 | Out-Null
$steps = @(
    @{ v = 'A'; s = '1,2' },
    @{ v = 'B'; s = '42,1,2' }
)
foreach ($st in $steps) {
    Write-Host ('=== {0} seeds {1} ===' -f $st.v, $st.s)
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script -Variant $st.v -Seeds $st.s
    Write-Host ('=== {0} exit={1} ===' -f $st.v, $LASTEXITCODE)
}
powercfg /change standby-timeout-ac 15 | Out-Null
Write-Host 'AB ALL FINISHED'
