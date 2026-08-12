. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.evaluation.cli") + $args
Invoke-ProjectPython -Arguments $commandArguments
