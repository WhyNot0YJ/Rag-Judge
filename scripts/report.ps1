. "$PSScriptRoot\_common.ps1"
$reportArguments = $args
if ($reportArguments.Count -eq 0) {
    $reportArguments = @(
        "--results-dir", (Join-Path $script:ProjectRoot "results\small"),
        "--ragchecker-dir", (Join-Path $script:ProjectRoot "results\small\ragchecker"),
        "--output-dir", (Join-Path $script:ProjectRoot "reports\small")
    )
}
$commandArguments = @("-m", "rag_benchmark.reporting.report") + $reportArguments
Invoke-ProjectPython -Arguments $commandArguments
