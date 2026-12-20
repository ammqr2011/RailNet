$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
& $py -m railnet_super_rail.check_artifact `
  --input model_data `
  --encoded full_artifact
