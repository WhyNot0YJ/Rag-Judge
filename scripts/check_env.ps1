. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.ops", "check") + $args
Invoke-ProjectPython -Arguments $commandArguments
