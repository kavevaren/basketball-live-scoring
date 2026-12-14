# Basketball YOLO: deteksi bola dan ring

Model YOLO11n yang di-fine-tune untuk mendeteksi **bola basket** dan **ring**. Repo ini berisi bobot model, hasil training, dan website demo yang menghitung skor otomatis ketika bola masuk ring.

| Class | ID |
| --- | --- |
| `basketball` | 0 |
| `rim` | 1 |

## Isi folder

```
model/basketball.pt   bobot model (5,5 MB)
results/              grafik dan angka hasil training
demo/                 website demo (FastAPI + halaman HTML)
run-demo.bat          jalankan demo di Windows
```

## Hasil

Diukur pada data validasi (60 gambar, 100 objek) dengan bobot terbaik:

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Semua | 0,941 | 0,736 | 0,806 | 0,593 |
| basketball | 0,901 | 0,657 | 0,692 | 0,558 |
| rim | 0,981 | 0,815 | 0,920 | 0,628 |

Ring dikenali dengan baik. Bola lebih sulit: sekitar sepertiga bola di data validasi tidak terdeteksi.

![Grafik training](results/results.png)

![Kurva precision-recall](results/BoxPR_curve.png)

![Confusion matrix](results/confusion_matrix_normalized.png)

Grafik lain (F1, precision, recall, confusion matrix) dan angka per epoch ada di folder [`results/`](results).

### Pengaturan training

| | |
| --- | --- |
| Model awal | `yolo11n.pt` (Ultralytics, pretrained COCO) |
| Data | 240 gambar train, 60 gambar validasi |
| Epoch | 100 |
| Ukuran gambar | 640 |
| Batch | 4 |
| GPU | NVIDIA RTX 3050 Ti Laptop (4 GB) |
| Lama training | sekitar 15 menit |

Semua argumen training ada di [`results/args.yaml`](results/args.yaml). Dataset tidak disertakan di repo ini.

## Memakai model

```python
from ultralytics import YOLO

model = YOLO("model/basketball.pt")
results = model.predict("gambar.jpg", conf=0.25)
results[0].show()
```

## Menjalankan demo

1. Pasang PyTorch sesuai GPU atau CPU kamu dari [pytorch.org](https://pytorch.org/get-started/locally/).
2. Pasang paket lain:

   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan server dari folder utama repo:

   ```bash
   python -m uvicorn demo.server:app --port 8002
   ```

   Di Windows bisa juga klik dua kali `run-demo.bat`.

4. Buka http://localhost:8002.

Cara pakai halaman demo:

1. Pilih video basket atau nyalakan webcam.
2. Klik **Deteksi ring otomatis**. Kalau ring tidak ketemu, pakai **Tandai ring manual** lalu klik dua ujung bibir ring.
3. Klik **Mulai hitung**. Setiap bola yang masuk dari atas ring menambah skor.

Video diproses di komputermu sendiri. Tidak ada data yang dikirim atau disimpan ke mana pun.

### Opsional: tim dari warna baju

Demo bisa menebak tim pencetak dari warna baju pemain. Fitur ini butuh model deteksi orang. Unduh `yolo11n.pt` dari [Ultralytics](https://docs.ultralytics.com/models/yolo11/) dan taruh di `model/yolo11n.pt`. Tanpa file itu, poin diberikan sesuai pengaturan ring di halaman.

### Pengaturan lewat environment variable

| Variable | Fungsi | Bawaan |
| --- | --- | --- |
| `MODEL` | Path model bola dan ring | `model/basketball.pt` |
| `PERSON_MODEL` | Path model orang | `model/yolo11n.pt` |
| `DEVICE` | Isi `cpu` untuk memaksa CPU | GPU bila ada |

## Keterbatasan

- Data training kecil (240 gambar), jadi akurasi bisa turun di lapangan, sudut kamera, atau pencahayaan yang berbeda.
- Model tidak membedakan tembakan 2 dan 3 poin. Nilai poin dipilih di halaman demo.
- Hitungan skor bisa terlewat kalau bola tertutup pemain tepat saat masuk ring, atau kamera merekam dari samping. Posisi kamera terbaik ada di belakang atau depan ring.

## Lisensi

Model ini hasil fine-tune dari YOLO11 milik [Ultralytics](https://github.com/ultralytics/ultralytics), yang berlisensi AGPL-3.0. Karena itu bobot model dan kode di repo ini juga dirilis dengan lisensi [AGPL-3.0](LICENSE). Untuk pemakaian komersial tertutup, lihat [lisensi Enterprise Ultralytics](https://www.ultralytics.com/license).
