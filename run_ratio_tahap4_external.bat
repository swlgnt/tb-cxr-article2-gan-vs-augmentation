@echo off
REM ======================================================================
REM  DESAIN RASIO - TAHAP 4: VALIDASI EKSTERNAL RSUD Haji  (PANDUAN_DESAIN_RASIO.md bagian 10)
REM    R12  07b_external_ratio.py   280 model artikel 2 diuji pada data rumah sakit, TANPA pelatihan ulang
REM  Syarat: tahap 3 sudah dijalankan (work_ratio\results\tables\all_runs.csv ada), folder work\ artikel 1
REM  masih ada (bobot run rasio orig), data di data\RSUD_Haji\data.csv + data\RSUD_Haji\imgs\...
REM  Lama: +-1-3 jam dengan GPU. Bila terhenti, jalankan ulang file ini: run yang selesai dilewati.
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_ratio.yaml
set CSV=data\RSUD_Haji\data.csv
set NAME=rsud_haji
set OUT=work_ratio\results\external\%NAME%

python -c "import torch, timm, pandas, statsmodels, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "%CSV%" (
    echo [GAGAL] %CSV% tidak ditemukan. Salin data.csv dan folder imgs RSUD Haji ke data\RSUD_Haji\
    pause
    exit /b 1
)

echo ===== R12a: pemeriksaan data dan checkpoint =====
python 07b_external_ratio.py --config %CFG% --csv %CSV% --name %NAME% --check || goto :error
echo.
echo Periksa tabel di atas: jumlah citra per kelas, citra yang tidak ditemukan, dan checkpoint 10/10 di
echo setiap rasio x strategi. Bila ada yang kurang, tutup jendela ini (Ctrl+C) dan baca panduan bagian 10.
pause

echo ===== R12b: prediksi + analisis =====
python 07b_external_ratio.py --config %CFG% --csv %CSV% --name %NAME% || goto :error

echo.
echo ======================================================
echo  TAHAP 4 SELESAI. Kirim untuk dicek:
echo    %OUT%\external_report.txt                ^(laporan utama^)
echo    %OUT%\pipeline_check.json                ^(cek pra-proses^)
echo    %OUT%\ext_internal_vs_external.csv
echo    %OUT%\figures\figE1_gain_internal_vs_external_tb_recall.png
echo    %OUT%\figures\figE2_baseline_internal_vs_external.png
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan work_ratio\logs\07b_external_%NAME%.log
pause
exit /b 1
