# Суралцсан чиглүүлэлт ашиглан A* хайлтын үр ашгийг сайжруулах нь

МУИС, Мэдээлэл, компьютерын ухааны тэнхим · Бакалаврын дипломын ажлын туршилтын код
Гүйцэтгэсэн: Э.Цэлмэг · Удирдагч: Дэд Проф. З.Цолмон

*Improving A\* search with learned guidance (TransPath) — experiment code for a bachelor thesis.*

## Товч агуулга

- [TransPath](https://github.com/airi-institute/transpath) (AAAI 2023) аргын Correction Factor (CF) ба Path Probability (PPM) хувилбаруудыг 4 төрлийн 309 торон бодлого дээр A\*, Weighted A\*, Dijkstra-тай харьцуулна.
- **Хязгаарласан CF (CF-clip):** засварын хүчин зүйлийг `1/w`-ээс доош оруулахгүй, `h / max(cf, 1/w)`. Ингэснээр олдох зам `C ≤ w·C*` баталгаатай болно (`run_learned.py`).
- Нэмэлт туршилт: MC dropout-д суурилсан итгэлцэл (`confidence.py`), PPM-ийг эрэмбийн алдагдлаар сургах (`train_ppm.py`), таамгийг олон хайлтад дахин ашиглах (`reuse.py`).
- Өөрийн газрын зураг дээр зам олох: `python find_path.py --img my_map.png`

Бүх хайлтын алгоритм `gridlib.py`-ийн `best_first` нэг функцээр хэрэгжсэн тул аргууд зөвхөн эвристикээрээ ялгаатай.


Энэ репозиторид дипломын **5-р бүлэг (Туршилт)**-ийн бүх кодыг багтаасан. Доорх алхмуудыг дарааллаар нь хийвэл тайланд орсон хүснэгт, зургийг өөрийн компьютер дээр дахин гаргаж авна.

---

## 0. Бэлтгэл

### Хоёр сонголт
| | Өөрийн компьютер | Google Colab (санал болгож байна) |
|---|---|---|
| Суулгах зүйл | Python 3.10+, git | Юу ч суулгахгүй, зөвхөн браузер |
| GPU | Ихэвчлэн байхгүй | Үнэгүй T4 GPU (сургалт 10–20 дахин хурдан) |
| Файл | `run_all.sh`, эсвэл алхам алхмаар | `colab_turshilt.ipynb` |

### Өөрийн компьютер дээр
```bash
git clone https://github.com/tselmeg51371/astar-learned-guidance
cd astar-learned-guidance
pip install -r requirements.txt
git clone https://github.com/airi-institute/transpath
```
`transpath/` хавтас нь энэ хавтас дотор байх ёстой (TransPath-ийн сургасан жин `transpath/weights/` дотор бий).
Windows дээр `python3` биш `python` гэж бичнэ.

---

## 1. Алхмууд

| # | Тушаал | Юу хийдэг | Гаралт | Тайлан дахь хэсэг | Хугацаа (CPU) |
|---|---|---|---|---|---|
| 1 | `python make_data.py test 75 1` | 4 төрлийн 300 тестийн бодлого үүсгэнэ | `data/test.npz` | Хүснэгт 5.3, Зураг 5.1 | 20 сек |
| 2 | `python make_data.py train 1000 7` | 4000 сургалтын бодлого | `data/train.npz` | 5.5-р хэсэг | 5 мин |
| 3 | `python run_baselines.py` | Dijkstra, A*, WA*; нягтралын туршилт | `res_baselines.json`, `res_sweep.json` | Хүснэгт 5.4, Зураг 5.2 | 30 сек |
| 4 | `python predict_tp.py` | TransPath-ийн бэлэн загвараар таамаг гаргана + 9 репо зураг нэмнэ | `data/test_all.npz`, `data/pred_transpath.npz` | Хүснэгт 5.5 | 1 мин |
| 5a | `python run_learned.py data/pred_transpath.npz ref` | A*(h*), WA*, бодит PPM | `res_learned_ref.json` | Хүснэгт 5.6 | 1 мин |
| 5b | `python run_learned.py data/pred_transpath.npz transpath` | CF, **хязгаарласан CF**, PPM Focal | `res_learned_transpath.json` | Хүснэгт 5.6, 5.8 | 3 мин |
| 6 | `python train.py unet cf 12 2` гэх мэт 4 тушаал | U-Net ба TransPath арх.-ыг сургана | `data/*.pt`, `data/log_*.json` | Хүснэгт 5.9 | **~2 цаг** (GPU: ~10 мин) |
| 7 | `python pred_own.py unet` → `python run_learned.py data/pred_unet.npz unet` (tp-д мөн адил) | Өөрийн загвараар хайлт | `res_learned_unet.json`, `res_learned_tpscratch.json` | Хүснэгт 5.9, Зураг 5.3 | 5 мин |
| 8 | `python timing.py` | Inference-ийн хугацаа | `res_timing.json` | Хүснэгт 5.7 | 10 сек |
| 9 | `python analysis.py` ба `python summarize.py res_learned_*.json` | Бүх хүснэгтийн тоо | дэлгэцэнд | Бүх хүснэгт | 30 сек |
| 10 | `python reuse.py` | Таамгийг дахин ашиглах (зорилго тогтмол) | `res_reuse.json` | Хүснэгт 5.12, Зураг 5.4 | 1 мин |
| 11 | `python confidence.py` | Итгэлцэлд суурилсан хязгаарласан CF (MC dropout) | `res_conf.json` | Хүснэгт 5.10 | 1.5 мин |
| 12 | `python train_ppm.py thr 12 2` (мөн `rank`, `rankhard`) | PPM-ийг өөр алдагдлаар сургах | `data/unet_f_*.pt` | 5.6.2-р хэсэг | ~1.5 цаг (GPU: ~5 мин) |
| 13 | `python eval_ppm.py` ба `python local_auc.py` | PPM загваруудыг Focal Search-ээр харьцуулах, ойрын AUC | `res_ppm*.json` | Хүснэгт 5.11 | 3 мин |
| 14 | `python figs.py`, `python fig_heat.py`, `python fig_reuse.py` | Зургууд | `fig/*.png` | Зураг 5.1–5.5 | 30 сек |

6-р алхмын 4 тушаал:
```bash
python train.py unet cf 12 2     # <архитектур> <зорилт> <эрин> <CPU thread>
python train.py unet f  12 2
python train.py tp   cf 6  2
python train.py tp   f  6  2
```

Бүгдийг нэг дор ажиллуулах: `bash run_all.sh`
Эхлээд ажиллаж байгаа эсэхийг хурдан шалгах: `EPOCHS_UNET=1 EPOCHS_TP=1 bash run_all.sh`

---

## 2. Миний үр дүнтэй тулгах

- **1–5-р алхам нь тодорхой үр (seed) ашигладаг** тул газрын зураг, A*/WA*/CF/Focal-ийн өргөтгөсөн зангилаа, замын өртөг тайлантай **яг ижил** гарах ёстой. Жишээ нь Хүснэгт 5.4-т A*-Octile нь forest 241, rooms 451, maze 1324, bugtrap 656 байна. Ялгаа гарвал NumPy-ийн хувилбарыг шалгаарай.
- **Хугацаа** (мс) таны компьютерээс хамаарч өөр гарна. Энэ нь хэвийн тул тайланд өөрийн тоогоо оруулна.
- **Сургалтын үр дүн** (6–7-р алхам) төхөөрөмж ба PyTorch-ийн хувилбараас хамааран бага зэрэг зөрнө. GPU дээр илүү олон эрин (жишээ нь 40) сургавал тайлан дахь U-Net, TransPath архитектурын үр дүн сайжрах магадлалтай. Ийм тохиолдолд 5.5-р хэсгийн тоо болон дүгнэлтийг шинэчилнэ.
- `analysis.py` нь хязгаарласан CF болон PPM Focal-ийн мөр бүрийн хажууд **"ХЯЗГААР биелсэн"** гэж бичнэ. Энэ нь 5.4-р хэсгийн өгүүлбэрийг туршилтаар шалгаж байгаа хэрэг.

---

## 3. Кодын бүтэц

| Файл | Агуулга |
|---|---|
| `reuse.py`, `confidence.py`, `train_ppm.py`, `eval_ppm.py`, `local_auc.py` | Хайлтыг цаашид сайжруулах туршилтууд (5.6-р хэсэг) |
| `gridlib.py` | **Гол сан:** эвристикүүд, Dijkstra (h*), `best_first()` = A* / WA* / CF / Focal, газрын зураг үүсгэгч, бодлого сонгох |
| `make_data.py` | Өгөгдөл үүсгэх, h*, cf, PPM-ийн бодит утга тооцох |
| `tpmodel.py` | TransPath сүлжээг ачаалах, оролт бэлдэх |
| `unet.py` | Attention-гүй U-Net |
| `train.py`, `pred_own.py` | Сургах, таамаг гаргах |
| `run_baselines.py`, `run_learned.py` | Хайлтын туршилтууд |
| `analysis.py`, `summarize.py`, `figs.py`, `fig_heat.py`, `timing.py` | Хүснэгт, зураг, хугацаа |

---

## 4. Гараар туршиж ойлгох (хамгаалалтад бэлдэх)

Python-ийг энэ хавтсанд нээгээд (`python` эсвэл Jupyter) доорхыг мөр мөрөөр нь ажиллуулж үзээрэй:

```python
import numpy as np
from gridlib import *

d = np.load('data/test_all.npz')
i = 230                                   # 225–299: bugtrap, 150–224: maze, 0–74: forest, 75–149: rooms
grid = d['maps'][i].astype(bool)
s = tuple(np.argwhere(d['starts'][i])[0]); t = tuple(np.argwhere(d['goals'][i])[0])
C_opt = d['hstar'][i][s]                  # оновчтой өртөг
h = octile_map(t)

r = best_first(grid, s, t, h)             # энгийн A*
print('A*   ', r['expanded'], r['cost'] / C_opt)

r = best_first(grid, s, t, h, w=1.5)      # Weighted A*
print('WA*  ', r['expanded'], r['cost'] / C_opt)

P = np.load('data/pred_transpath.npz')
cf = P['cf'][i]
r = best_first(grid, s, t, h / np.maximum(cf, 0.1))      # TransPath CF
print('CF   ', r['expanded'], r['cost'] / C_opt)

w = 1.25
r = best_first(grid, s, t, h / np.maximum(cf, 1 / w))    # Хязгаарласан CF (таны санал)
print('clip ', r['expanded'], r['cost'] / C_opt, '<=', w)

r = best_first(grid, s, t, h, focal_w=1.25, secondary=P['f'][i])   # PPM Focal
print('Focal', r['expanded'], r['cost'] / C_opt)
```

Өөрөө өөрчилж үзэх санаанууд:
1. `w`-г 1.05, 2, 3 болгоод зангилааны тоо ба `C/C*` хэрхэн өөрчлөгдөхийг ажигла. Хязгаарласан CF үргэлж `C/C* <= w` байгаа эсэхийг шалга.
2. `gridlib.py` дахь `GENERATORS`-т шинэ төрлийн газрын зураг (жишээ нь спираль) нэмээд 1→5-р алхмыг дахин ажиллуул. Энэ нь ерөнхийшүүлэх чадварын шинэ туршилт болно.
3. `r['closed']` нь өргөтгөсөн нүднүүдийн маск юм. `plt.imshow(r['closed'])` гэж харвал Зураг 5.4 шиг зураг гарна.

---

## 6. Үр дүнг дэлгэцэнд харах (`show_demo.py`)

Нэг бодлого дээр бүх аргыг ажиллуулж, хүснэгт ба зургийг шууд харуулна (1–5-р алхмыг өмнө нь хийсэн байх ёстой):
```bash
python show_demo.py                 # 230-р бодлого (урхи), w = 1.25
python show_demo.py --i 160         # лабиринт
python show_demo.py --i 10 --w 1.5  # ой, w = 1.5
python show_demo.py --map --seed 3  # 4 төрлийн газрын зургийг шинээр үүсгэж харуулна
```
Бодлогын дугаар: 0–74 forest, 75–149 rooms, 150–224 maze, 225–299 bugtrap, 300–308 repo-OOD.

- Terminal-д арга бүрийн зангилааны тоо, A*-тай харьцуулсан харьцаа, $C/C^*$, хугацаа хэвлэгдэнэ.
- Зураг `fig/demo_<дугаар>.png` болж хадгалагдана. Дэлгэц байвал (Windows 11-ийн WSL, Linux desktop) тусдаа цонхонд нээгдэнэ.
- WSL дээр цонх нээгдэхгүй бол хадгалсан зургийг Windows-оос нээнэ: `explorer.exe fig` гэж бичвэл хавтас нээгдэнэ.

---

## 7. Түгээмэл алдаа

| Алдаа | Шийдэл |
|---|---|
| `ModuleNotFoundError: einops` | `pip install einops` |
| `FileNotFoundError: .../weights/cf.pth` | `transpath/` хавтас энэ хавтас дотор байгаа эсэхийг шалга, эсвэл `TRANSPATH_DIR=/зам/transpath` гэж тохируул |
| `data/test_all.npz` олдсонгүй | 4-р алхмыг (predict_tp.py) эхэлж ажиллуул |
| Сургалт хэт удаан | Colab GPU ашигла, эсвэл эриний тоог багасга (тайланд хэдэн эрин сургаснаа заавал бич) |

## Өөрийн газрын зураг дээр зам олох (`find_path.py`)

| Команд | Юу хийх |
|---|---|
| `python find_path.py --img my_map.png` | Зургаас (бараан = саад) газрын зураг уншиж, эхлэл/зорилгыг автоматаар сонгоно |
| `python find_path.py --img my_map.png --start 30,32 --goal 32,58 --w 1.5` | Эхлэл, зорилгыг "мөр,багана" (0–63) хэлбэрээр өгнө |
| `python find_path.py --txt my_map.txt` | Текст газрын зураг: `#` саад, `.` сул, `S` эхлэл, `G` зорилго |
| `python find_path.py --gen maze` | Санамсаргүй газрын зураг (forest, rooms, maze, bugtrap) |

A*, TransPath CF, CF-clip, PPM Focal-аар зам тооцоолж, хүснэгт хэвлэн, `fig/find_path.png`-д зам ба шалгасан нүдийг зурна. Газрын зургийг 64×64 болгон жижигрүүлнэ (TransPath-ийн оролтын хэмжээ).
