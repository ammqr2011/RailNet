$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
& $py -m railnet_super_rail.cli inventory `
  --input model_data `
  --output inventory.json
