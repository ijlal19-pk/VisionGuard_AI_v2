$ErrorActionPreference = "Stop"

if (-not (Test-Path "venv")) {
    python -m venv venv
}

.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

$filtered = Get-Content "requirements.txt" | Where-Object { $_ -and ($_ -notin @("torch", "torchvision")) }
pip install $filtered

python -c "import torch; cuda = torch.cuda.is_available(); name = torch.cuda.get_device_name(0) if cuda else 'CPU'; vram = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if cuda else 0; print(f'torch={torch.__version__} cuda={cuda} device={name} vram_gb={vram}')"
