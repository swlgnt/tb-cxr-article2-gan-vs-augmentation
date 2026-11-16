@echo off
REM ======================================================================
REM  DESAIN RASIO - TAHAP 5: KONTROL AUGMENTASI  (PANDUAN_DESAIN_RASIO.md bagian 11)
REM    R13a 03_run_experiments.py   80 run baru: classic_aug + gan_gap100_aug x 4 rasio x 2 model x 5 seed
REM    R13b 07c_aug_control.py      prediksi RSUD Haji untuk run baru + analisis kontras K1-K4
REM  Config: config_ratio_aug.yaml (HANYA untuk tahap ini). 280 run lama tidak disentuh.
REM  Lama: +-22-28 jam (RTX 3050). Aman diulang: run yang selesai dilewati, yang terputus dilanjutkan.
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM  JANGAN dijalankan bersamaan dengan .bat lain pada GPU yang sama.
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_ratio_aug.yaml
set CSV=data\RSUD_Haji\data.csv
set WD=work_ratio

python -c "import torch, timm, pandas, statsmodels, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "%WD%\results\external\rsud_haji\external_report.txt" (
    echo [GAGAL] Tahap 4 ^(validasi eksternal^) belum dijalankan.
    pause
    exit /b 1
)

echo ===== R13a: daftar run yang akan dilatih =====
python 03_run_experiments.py --config %CFG% --strategies classic_aug,gan_gap100_aug --dry-run || goto :error
echo.
echo Harus tertulis "Grid: 80 run". Tekan tombol apa saja untuk mulai melatih, atau tutup jendela ini.
pause
echo ===== R13a: pelatihan 80 run =====
python 03_run_experiments.py --config %CFG% --strategies classic_aug,gan_gap100_aug || goto :error

echo ===== R13b: prediksi RSUD Haji + analisis =====
python 07c_aug_control.py --config %CFG% --csv %CSV% || goto :error

echo.
echo ======================================================
echo  TAHAP 5 SELESAI. Kirim untuk dicek:
echo    %WD%\results\aug_control\aug_control_report.txt
echo    %WD%\results\aug_control\aug_control_by_ratio.csv
echo    %WD%\results\aug_control\aug_control_slopes.csv
echo    %WD%\results\aug_control\aug_control_status.csv
echo    %WD%\results\aug_control\figA1_aug_control.png
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
