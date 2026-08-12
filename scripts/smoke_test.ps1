. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.run_all", "--stage", "smoke") + $args
Invoke-ProjectPython -Arguments $commandArguments
