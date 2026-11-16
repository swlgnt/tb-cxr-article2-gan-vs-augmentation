@echo off
REM ======================================================================
REM  DESAIN RASIO - TAHAP 2: GAN per rasio  (lihat PANDUAN_DESAIN_RASIO.md bagian 7)
REM    Untuk rasio 10, 20, 50:
REM      R4  latih GAN hanya dari citra TB subset rasio itu (02b_train_gan_ratio.py)
REM      R5  bangkitkan citra sintetis (02c_generate_synthetic.py, kode artikel 1)
REM      R6  pemeriksaan citra sintetis a, b, c (09_synthetic_checks.py; juri uji a = baseline rasio orig)
REM    R7  run GAN: gan_gap50 + gan_gap100 x rasio x 2 model x 5 seed (60 run, +-19 jam)
REM  SYARAT: tahap 1 selesai (run baseline rasio 10/20/50 dibutuhkan oleh uji b).
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM  Aman diulang: GAN/run yang sudah selesai dilewati, yang terputus dilanjutkan.
REM  JANGAN dijalankan bersamaan dengan .bat lain pada GPU yang sama.
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_ratio.yaml
set WD=work_ratio

python -c "import torch, timm, yaml, sklearn, torch_fidelity" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "%WD%\setup_report.json" (
    echo [GAGAL] Tahap 1 belum dijalankan ^(run_ratio_tahap1.bat^).
    pause
    exit /b 1
)
python -c "import sys,pathlib as p; r=p.Path(r'%WD%/results/runs'); m=[f'fix_majority__r{a}__baseline__resnet50__s{s}' for a in (10,20,50) for s in (42,43,44) if not (r/f'fix_majority__r{a}__baseline__resnet50__s{s}'/'metrics.json').exists()]; print('[PERINGATAN] run baseline belum selesai:', *m, sep='\n  ') if m else None; sys.exit(1 if m else 0)"
if errorlevel 1 (
    echo        Uji b ^(train-on-synthetic^) butuh run baseline di atas. Selesaikan tahap 1 dulu,
    echo        atau tekan tombol apa saja untuk tetap lanjut ^(hasil uji b rasio itu akan kosong^).
    pause
)

for %%R in (10 20 50) do (
    echo.
    echo ===== R4: GAN rasio %%R =====
    python 02b_train_gan_ratio.py --config %CFG% --ratio %%R || goto :error
    if exist "%WD%\gan\gan_r%%R\best_G.pt" (
        if not exist "%WD%\synthetic\gan_r%%R\synthetic.csv" (
            echo ===== R5: citra sintetis rasio %%R =====
            python 02c_generate_synthetic.py --config %CFG% --name gan_r%%R || goto :error
        )
        if not exist "%WD%\diagnostics\synthetic_checks\gan_r%%R\synthetic_checks_report.txt" (
            echo ===== R6: pemeriksaan citra sintetis rasio %%R =====
            python 09_synthetic_checks.py --config %CFG% --ratio %%R || goto :error
        )
    ) else (
        echo [PERINGATAN] GAN rasio %%R tidak lolos penjaga memorisasi: strategi GAN rasio ini TIDAK dijalankan.
        echo              Lihat %WD%\gan\gan_r%%R\done.json dan fid_log.csv - laporkan sebagai temuan.
    )
)

REM rasio yang punya citra sintetis -> daftar untuk 03_run_experiments.py
set GANR=
python -c "import pathlib as p; w=p.Path(r'%WD%'); open(w/'logs'/'gan_ratios.txt','w').write(','.join(r for r in ('10','20','50') if (w/'synthetic'/('gan_r'+r)/'synthetic.csv').exists()))" || goto :error
set /p GANR=<"%WD%\logs\gan_ratios.txt"
if "%GANR%"=="" (
    echo [INFO] Tidak ada generator yang lolos. Run GAN dilewati.
    goto :done
)

echo.
echo ===== Pemeriksaan: daftar run GAN yang belum selesai ^(rasio %GANR%^) =====
python 03_run_experiments.py --config %CFG% --ratios %GANR% --strategies gan_gap50,gan_gap100 --dry-run || goto :error
echo.
echo [INFO] Sebelum melatih, BACA laporan pemeriksaan tiap rasio:
echo          %WD%\diagnostics\synthetic_checks\gan_r^<rasio^>\synthetic_checks_report.txt
echo        Tekan tombol apa saja untuk mulai run GAN, atau tutup jendela ini untuk batal.
pause
echo ===== R7: run GAN =====
python 03_run_experiments.py --config %CFG% --ratios %GANR% --strategies gan_gap50,gan_gap100 || goto :error

:done
echo.
echo ======================================================
echo  TAHAP 2 SELESAI. Lihat:
echo    %WD%\gan\gan_r^<rasio^>\done.json  dan  samples\
echo    %WD%\synthetic\gan_r^<rasio^>\quality_report.json
echo    %WD%\diagnostics\synthetic_checks\gan_r^<rasio^>\synthetic_checks_report.txt
echo  Tahap 3 ^(analisis^) menyusul.
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
