$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
& $py -m railnet_model_compiler.cli `
  --input model_data `
  --inventory inventory.json `
  --artifact full_artifact `
  --output compiled_gemma3
