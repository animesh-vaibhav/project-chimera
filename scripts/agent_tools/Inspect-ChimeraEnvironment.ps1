[CmdletBinding()]
param(
    [string]$ProjectRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path -LiteralPath $ProjectRoot).Path
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$outDir = Join-Path $root '_chimera_audit'
New-Item -ItemType Directory -Path $outDir -Force | Out-Null
$outFile = Join-Path $outDir "environment_$stamp.txt"

function Add-Section([string]$Title) {
    Add-Content -LiteralPath $outFile -Value "`r`n===== $Title ====="
}
function Add-CommandOutput([string]$Title, [scriptblock]$Command) {
    Add-Section $Title
    try { & $Command 2>&1 | Out-String | Add-Content -LiteralPath $outFile }
    catch { "ERROR: $_" | Add-Content -LiteralPath $outFile }
}

"Project CHIMERA environment snapshot (read-only except this report)" | Set-Content -LiteralPath $outFile
"Timestamp: $(Get-Date -Format o)`r`nProject: $root" | Add-Content -LiteralPath $outFile
Add-CommandOutput 'PowerShell and OS' { $PSVersionTable; Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,OSArchitecture }
Add-CommandOutput 'Git status' { git -C $root status --short --branch }
Add-CommandOutput 'Python resolution' { Get-Command python -ErrorAction SilentlyContinue | Format-List Source,Version; python --version; python -c "import sys; print(sys.executable); print(sys.version)" }
Add-CommandOutput 'pip version and package consistency' { python -m pip --version; python -m pip check }
Add-CommandOutput 'Full pip freeze' { python -m pip freeze --all }
Add-CommandOutput 'Core package versions' {
@'
import importlib.metadata as md
mods = ['numpy','scipy','pandas','PyYAML','fastparquet','scikit-learn','matplotlib','seaborn','pydantic','sounddevice','librosa','pynput','soundfile','opencv-python','opencv-contrib-python','mediapipe','torch','torchvision','snntorch','laya','fastapi','uvicorn','websockets','flygym','mujoco','onnxruntime','onnxruntime-directml','onnxruntime-gpu']
for name in mods:
    try: print(f'{name}=={md.version(name)}')
    except md.PackageNotFoundError: print(f'{name}: NOT INSTALLED')
try:
    import onnxruntime as ort
    print('ONNX providers:', ort.get_available_providers())
except Exception as exc: print('ONNX import error:', repr(exc))
try:
    import cv2, mediapipe
    print('cv2:', cv2.__version__, 'mediapipe:', mediapipe.__version__)
except Exception as exc: print('CV import error:', repr(exc))
try:
    import torch, torchvision, snntorch
    print('torch:', torch.__version__, 'torchvision:', torchvision.__version__, 'snntorch:', getattr(snntorch,'__version__','version not exposed'))
except Exception as exc: print('Torch import error:', repr(exc))
try:
    import flygym, mujoco
    print('flygym:', getattr(flygym,'__version__','version not exposed'), 'mujoco:', mujoco.__version__)
except Exception as exc: print('FlyGym import error:', repr(exc))
'@ | python -
}
Add-CommandOutput 'Top-level inventory (excluding .venv and caches)' {
    Get-ChildItem -LiteralPath $root -Force | Select-Object Mode,Length,LastWriteTime,Name
}
Add-CommandOutput 'Protected data artifact counts' {
    $extensions = @('.npz','.npy','.wav','.flac','.parquet','.csv','.jsonl','.pt','.pth','.onnx','.task','.ipynb')
    Get-ChildItem -LiteralPath $root -File -Recurse -ErrorAction SilentlyContinue |
      Where-Object { $extensions -contains $_.Extension.ToLowerInvariant() -and $_.FullName -notmatch '[\\/]\.venv[\\/]' } |
      Group-Object { $_.Extension.ToLowerInvariant() } |
      Sort-Object Name | ForEach-Object { '{0}: {1} files, {2:N0} bytes' -f $_.Name,$_.Count,(($_.Group | Measure-Object Length -Sum).Sum) }
}
Write-Host "Environment report written to: $outFile" -ForegroundColor Green
Write-Host 'This helper did not install/uninstall packages or alter source/data files.'
