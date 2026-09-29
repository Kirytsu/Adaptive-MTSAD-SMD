# Thin wrapper: activates the project venv and forwards every CLI argument
# straight to `run.py`. All real configuration lives in `experiment/configs/`.
#
# Examples:
#     .\run_gpu.ps1
#     .\run_gpu.ps1 --preset baseline --scenario s1,s3 --machine 3-4
#     .\run_gpu.ps1 --preset baseline --models lstm_ae,usad

$ErrorActionPreference = "Stop"
$root = "C:\Users\Nathanael Valen\OneDrive\Dokumen\1_Kuliah\Semester 7\Proposal"
$py   = Join-Path $root ".venv\Scripts\python.exe"

Set-Location $root
& $py run.py @args
