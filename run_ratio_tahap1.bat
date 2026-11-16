@echo off
REM ======================================================================
REM  DESAIN RASIO - TAHAP 1  (lihat PANDUAN_DESAIN_RASIO.md)
REM    1. Siapkan folder work_ratio dari hasil artikel 1 (work\ hanya DIBACA)
REM    2. Pemeriksaan citra sintetis GAN artikel 1 (09_synthetic_checks.py, +-1 jam)
REM    3. Run strategi NON-GAN untuk rasio 10, 20, 50 (2 model x 5 strategi x 5 seed = 150 run, +-40 jam)
REM  WAJIB dijalankan dari "Anaconda Prompt" SETELAH:  conda activate tbstudy
REM  Aman diulang: langkah/run yang sudah selesai dilewati, run yang terputus dilanjutkan.
REM  JANGAN dijalankan bersamaan dengan .bat lain pada GPU yang sama.
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_ratio.yaml
set WD=work_ratio
set NONGAN=baseline,weighted_ce,focal,classic_gap50,classic_gap100

python -c "import torch, timm, yaml, sklearn" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "work\splits\test.csv" (
    echo [GAGAL] Hasil artikel 1 tidak ditemukan di folder work\.
    echo         Desain rasio memakai ulang split, run rasio orig, dan generator GAN dari folder itu.
    pause
    exit /b 1
)

echo ===== R1: siapkan folder %WD% (verifikasi split + impor run orig + generator GAN) =====
python 10_setup_ratio_study.py --config %CFG% || goto :error

echo.
echo ===== R2: pemeriksaan citra sintetis GAN artikel 1 (a, b, c) =====
python 09_synthetic_checks.py --config %CFG% --ratio orig || goto :error
echo.
echo [INFO] Laporan: %WD%\diagnostics\synthetic_checks\gan_rorig\synthetic_checks_report.txt
echo        Kirimkan laporan itu + fig_a_most_least_tb.png untuk diputuskan (lanjut GAN per rasio atau tidak).
echo        Run non-GAN di bawah TIDAK bergantung pada hasil ini, jadi boleh langsung dimulai.
echo.

echo ===== Pemeriksaan: daftar run non-GAN yang belum selesai =====
python 03_run_experiments.py --config %CFG% --ratios 10,20,50 --strategies %NONGAN% --dry-run || goto :error
echo.
echo [INFO] Seharusnya 150 run: rasio 10/20/50 x %NONGAN% x resnet50/densenet201 x 5 seed.
echo        Tekan tombol apa saja untuk mulai melatih (+-40 jam), atau tutup jendela ini untuk batal.
pause

echo ===== R3: pelatihan strategi non-GAN, rasio 10/20/50 =====
python 03_run_experiments.py --config %CFG% --ratios 10,20,50 --strategies %NONGAN% || goto :error

echo.
echo ======================================================
echo  TAHAP 1 SELESAI. Lihat:
echo    %WD%\setup_report.json
echo    %WD%\diagnostics\synthetic_checks\gan_rorig\synthetic_checks_report.txt
echo    %WD%\results\runs_status.csv
echo  Tahap 2 (GAN per rasio) dan tahap 3 (analisis) menyusul.
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
