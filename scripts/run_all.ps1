. "$PSScriptRoot\_common.ps1"

if ($args.Count -eq 0) {
    $runArguments = @("--stage", "smoke")
}
else {
    $runArguments = $args
}
$commandArguments = @("-m", "rag_benchmark.run_all") + $runArguments
Invoke-ProjectPython -Arguments $commandArguments
