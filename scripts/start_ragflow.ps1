. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.ops", "start") + $args
Invoke-ProjectPython -Arguments $commandArguments
