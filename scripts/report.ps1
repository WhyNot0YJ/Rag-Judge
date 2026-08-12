. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.reporting.report") + $args
Invoke-ProjectPython -Arguments $commandArguments
