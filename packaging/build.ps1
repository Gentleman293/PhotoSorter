# Сборка PhotoSorter для Windows (лёгкая версия, без нейросети).
# Запуск из корня репозитория:
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
$ErrorActionPreference = "Stop"

python -m venv .venv-build
$py = ".\.venv-build\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -e ".[dev,build]"

# Проверки (тесты нейросети пропускаются, если torch не установлен)
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Тесты не прошли" }

# Программа в папке dist\PhotoSorter
& $py -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\photosorter.spec
if ($LASTEXITCODE -ne 0) { throw "Сборка не удалась" }

# Архив для скачивания
Compress-Archive -Path dist\PhotoSorter\* -DestinationPath dist\PhotoSorter-windows-x64.zip -Force

# Установщик (нужен Inno Setup 6: https://jrsoftware.org/isinfo.php)
$iscc = Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"
if (Test-Path $iscc) {
    & $iscc packaging\photosorter.iss
} else {
    Write-Host "Inno Setup не найден, установщик пропущен."
}
Write-Host "Готово: dist\PhotoSorter-windows-x64.zip"
