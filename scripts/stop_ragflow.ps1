. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.ops", "stop") + $args
Invoke-ProjectPython -Arguments $commandArguments
