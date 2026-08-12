. "$PSScriptRoot\_common.ps1"
$evaluationArguments = $args
if ($evaluationArguments.Count -eq 0) {
    $evaluationArguments = @(
        "--results-dir", (Join-Path $script:ProjectRoot "results\small"),
        "--output-dir", (Join-Path $script:ProjectRoot "results\small\ragchecker")
    )
}
$commandArguments = @("-m", "rag_benchmark.evaluation.cli") + $evaluationArguments
Invoke-ProjectPython -Arguments $commandArguments
