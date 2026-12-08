#!/usr/bin/env bash
# Бүх туршилтыг дарааллаар нь ажиллуулна.  Хурдан шалгах:  EPOCHS_UNET=1 EPOCHS_TP=1 bash run_all.sh
set -e
cd "$(dirname "$0")"
EU=${EPOCHS_UNET:-12}; ET=${EPOCHS_TP:-6}; TH=${THREADS:-2}
[ -d transpath ] || git clone https://github.com/airi-institute/transpath
echo "[1/9] Тестийн өгөгдөл";            python make_data.py test 75 1
echo "[2/9] Сургалтын өгөгдөл (~5 мин)"; python make_data.py train 1000 7
echo "[3/9] Уламжлалт аргууд";           python run_baselines.py
echo "[4/9] TransPath таамаг";            python predict_tp.py
echo "[5/9] Хайлт: жишиг ба TransPath";   python run_learned.py data/pred_transpath.npz ref
                                          python run_learned.py data/pred_transpath.npz transpath
echo "[6/9] Загвар сургах (урт!)"
python train.py unet cf $EU $TH; python train.py unet f $EU $TH
python train.py tp cf $ET $TH;   python train.py tp f $ET $TH
echo "[7/9] Өөрийн загваруудаар хайлт"
python pred_own.py unet; python run_learned.py data/pred_unet.npz unet
python pred_own.py tp;   python run_learned.py data/pred_tp.npz tpscratch
echo "[8/9] Хугацаа";                    python timing.py
echo "[+] Хайлтыг цаашид сайжруулах туршилтууд (5.6-р хэсэг)"
python reuse.py; python confidence.py            # хугацаа хэмждэг тул сургалтаас өмнө
python train_ppm.py thr $EU $TH; python train_ppm.py rank $EU $TH; python train_ppm.py rankhard $EU $TH
python eval_ppm.py; python local_auc.py
echo "[9/9] Хүснэгт ба зураг"
python analysis.py > results_tables.txt
python summarize.py res_learned_ref.json res_learned_transpath.json res_learned_unet.json res_learned_tpscratch.json >> results_tables.txt
python figs.py; python fig_heat.py; python fig_reuse.py
echo "Дууслаа: results_tables.txt, fig/"
