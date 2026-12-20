$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
& $py -m railnet_super_rail.cli encode `
  --input model_data `
  --output full_artifact `
  --block-elements 65536
