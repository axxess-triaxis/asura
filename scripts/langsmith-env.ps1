<#
.SYNOPSIS
  Run one Asura command with LangSmith on, taking the API key from the clipboard.

.DESCRIPTION
  Copy your LangSmith API key (it starts with lsv2_), then run for example:

    pwsh -File scripts/langsmith-env.ps1 python -m asura.train experiments/configs/smoke.json --set train.steps=50

  Every argument is the command to run (no script parameters, so flags such as -m pass
  through). The agent id is "asura" unless ASURA_LANGSMITH_AGENT_ID names another.

  The key is read from the clipboard, checked for the lsv2_ prefix, and the current
  clipboard item is replaced. The script never prints the key, writes it to disk, or
  stores it in a user or machine variable; it is set only in this script's process and
  the command it starts. Windows clipboard history (Win+V) and cloud clipboard sync keep
  their own copy: the script warns when history is on. Turn history off, or delete the
  entry from Win+V, after running it.
  LANGSMITH_PROJECT, LANGCHAIN_PROJECT and LANGCHAIN_SESSION are removed so the
  agent address is the only destination.
#>
$ErrorActionPreference = "Stop"
$Command = @($args)
if ($Command.Count -gt 0 -and $Command[0] -eq "--") { $Command = @($Command | Select-Object -Skip 1) }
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
$history = Get-ItemProperty "HKCU:\Software\Microsoft\Clipboard" -Name EnableClipboardHistory -ErrorAction SilentlyContinue
if ($history -and $history.EnableClipboardHistory -eq 1) {
    Write-Warning "Clipboard history (Win+V) is on, so it still holds the key. Delete that entry from Win+V, or turn history off."
}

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
