<#
.SYNOPSIS
  Run one Asura command with LangSmith on, taking the API key from the clipboard.

.DESCRIPTION
  Copy your LangSmith API key (it starts with lsv2_), then run for example:

    pwsh -File scripts/langsmith-env.ps1 python -m asura.train experiments/configs/smoke.json --set train.steps=50

  Every argument is the command to run (no script parameters, so flags such as -m pass
  through). The agent id is "asura" unless ASURA_LANGSMITH_AGENT_ID names another.

  The key is read from the clipboard, checked for the lsv2_ prefix, and the clipboard
  is cleared. The key lives only in this script's process and the command it starts:
  it is never printed, written to disk, or stored in a user or machine variable.
  LANGSMITH_PROJECT, LANGCHAIN_PROJECT and LANGCHAIN_SESSION are removed so the
  agent address is the only destination.
#>
$ErrorActionPreference = "Stop"
$Command = @($args | Where-Object { $_ -ne "--" })
$AgentId = if ($env:ASURA_LANGSMITH_AGENT_ID) { $env:ASURA_LANGSMITH_AGENT_ID } else { "asura" }

if ($Command.Count -eq 0) {
    throw "Give the command to run, for example: python -m asura.train experiments/configs/smoke.json"
}

$key = (Get-Clipboard -Raw)
if ($null -ne $key) { $key = $key.Trim() }
if (-not $key -or -not $key.StartsWith("lsv2_")) {
    throw "The clipboard does not hold a LangSmith key (expected the lsv2_ prefix). Copy the key, then run this again."
}
Set-Clipboard -Value " "

foreach ($name in "LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", "LANGCHAIN_SESSION") {
    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
}
$env:LANGSMITH_API_KEY = $key
$env:ASURA_LANGSMITH_TRACE = "1"
$env:LANGSMITH_AGENT_ID = $AgentId
$env:LANGSMITH_AGENT_ENVIRONMENT = "local"
Remove-Variable key

try {
    $exe, $rest = $Command
    & $exe @rest
    exit $LASTEXITCODE
}
finally {
    Remove-Item Env:LANGSMITH_API_KEY -ErrorAction SilentlyContinue
}
