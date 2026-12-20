# UAS_PCD
# 🌱 Sistem Identifikasi Penyakit Daun Kacang Menggunakan YOLOv8n-CLS

## 📌 Deskripsi Proyek

Proyek ini merupakan implementasi Deep Learning untuk mengidentifikasi penyakit pada daun kacang (*Bean Leaf Disease Classification*) menggunakan algoritma **YOLOv8n-CLS (YOLOv8 Nano Classification)**.

Sistem ini dikembangkan untuk mengklasifikasikan citra daun kacang ke dalam tiga kategori:

1. **Angular Leaf Spot** – Penyakit bercak daun bersudut.
2. **Bean Rust** – Penyakit karat daun kacang.
3. **Healthy** – Daun dalam kondisi sehat.

Model dilatih menggunakan dataset citra daun kacang dan diimplementasikan ke dalam aplikasi berbasis web menggunakan Streamlit. Pengguna dapat mengunggah gambar daun untuk mendapatkan hasil klasifikasi, nilai confidence, waktu inferensi, serta rekomendasi penanganan awal.

## 🎯 Tujuan Proyek

- Menerapkan metode Deep Learning untuk klasifikasi penyakit daun kacang.
- Mengembangkan model klasifikasi menggunakan YOLOv8n-CLS.
- Mengevaluasi performa model berdasarkan metrik klasifikasi.
- Melakukan ekspor model ke format ONNX.
- Mengimplementasikan model ke dalam aplikasi web menggunakan Streamlit.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Google Colab | Lingkungan pengembangan dan training |
| YOLOv8n-CLS | Model klasifikasi citra |
| Ultralytics | Framework implementasi YOLO |
| PyTorch | Framework Deep Learning |
| OpenCV | Pemrosesan citra |
| NumPy | Operasi numerik |
| Pandas | Pengolahan data |
| Scikit-learn | Evaluasi model |
| Matplotlib | Visualisasi hasil |
| ONNX | Format ekspor model |
| ONNX Runtime | Menjalankan model ONNX |
| Streamlit | Implementasi aplikasi web |

## 📂 Struktur Repository

```text
penelitian-daun-kacang/
│
├── notebooks/
│   └── YOLOv8n_Classification.ipynb
│
├── app/
│   └── app.py
│
├── results/
│   ├── confusion_matrix.png
│   ├── results.csv
│   └── results.png
│
├── laporan/
│   └── yolov8n_cls_beans_best.pt
│
├── requirements.txt
│
└── README.md
```

**Keterangan:**
- `notebooks/`: Notebook Google Colab untuk preprocessing, training, dan evaluasi model.
- `app/`: Source code aplikasi Streamlit.
- `results/`: Hasil training dan evaluasi model.
- `laporan/`: Model terbaik hasil training dalam format `.pt`.
- `requirements.txt`: Daftar library yang diperlukan.

*Catatan: Struktur folder di atas merupakan contoh. Sesuaikan dengan lokasi file yang benar pada repository.*

## 🚀 Cara Menjalankan Proyek

### 1. Clone Repository

Pastikan Git sudah terinstal, kemudian jalankan perintah:

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
```

Masuk ke direktori proyek:

```bash
cd REPOSITORY
```

Ganti `USERNAME` dan `REPOSITORY` sesuai akun dan nama repository GitHub.

### 2. Membuat Virtual Environment

Disarankan menggunakan virtual environment agar library proyek tidak bercampur dengan proyek Python lainnya.

```bash
python -m venv venv
```

Aktifkan virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Instalasi Dependencies

Instal seluruh library yang diperlukan:

```bash
pip install -r requirements.txt
```

Jika belum tersedia file `requirements.txt`, instal library utama secara manual:

```bash
pip install ultralytics streamlit torch torchvision pillow numpy pandas matplotlib scikit-learn opencv-python onnx onnxruntime
```

### 4. Menyiapkan Model

Pastikan file model hasil training tersedia pada lokasi:

```text
laporan/yolov8n_cls_beans_best.pt
```

Aplikasi juga mendukung lokasi alternatif:

```text
runs/classify/beans_yolov8n_cls/weights/best.pt
```

Pastikan nama dan lokasi model sesuai dengan konfigurasi pada `app.py`.

**Penting:** File model `.pt` harus tersedia sebelum aplikasi dijalankan. Model tidak otomatis diunduh ketika menjalankan aplikasi.

### 5. Menjalankan Aplikasi Streamlit

Jalankan perintah berikut dari direktori utama proyek:

```bash
streamlit run app/app.py
```

Jika file `app.py` berada langsung di direktori utama:

```bash
streamlit run app.py
```

Setelah berhasil, aplikasi dapat diakses melalui browser pada alamat:

```text
http://localhost:8501
```

## 🖥️ Cara Menggunakan Aplikasi

1. Buka aplikasi melalui browser.
2. Pilih sumber gambar:
   - Gunakan contoh gambar dari dataset test.
3. Pilih atau unggah gambar daun kacang.
4. Klik tombol **Identifikasi Penyakit**.
5. Tunggu proses klasifikasi selesai.
6. Lihat hasil identifikasi yang ditampilkan.

Informasi yang ditampilkan meliputi:

- Kelas penyakit hasil prediksi.
- Nilai confidence.
- Waktu inferensi.
- Probabilitas masing-masing kelas.
- Deskripsi penyakit.
- Gejala penyakit.
- Rekomendasi penanganan awal.

## 🧠 Training Model Menggunakan Google Colab

Training model dapat dilakukan melalui notebook yang tersedia pada direktori `notebooks/`.

Langkah-langkah:

1. Buka Google Colab melalui https://colab.research.google.com/.
2. Pilih menu **File → Upload notebook**.
3. Unggah file notebook `.ipynb` dari repository.
4. Hubungkan Google Colab dengan Google Drive jika dataset disimpan di Drive.
5. Pastikan dataset tersedia dan struktur direktori sudah sesuai.
6. Jalankan setiap cell secara berurutan.
7. Tunggu proses training dan evaluasi selesai.
8. Simpan model terbaik dan hasil evaluasi.

Model terbaik disimpan dalam format `.pt` dan dapat digunakan untuk proses inferensi maupun implementasi aplikasi.

## 📊 Evaluasi Model

Evaluasi dilakukan untuk mengetahui kemampuan model dalam mengklasifikasikan penyakit daun kacang.

Metrik evaluasi yang digunakan:

| Metrik | Keterangan |
|---|---|
| Accuracy | Mengukur persentase prediksi yang benar |
| Precision | Mengukur ketepatan hasil prediksi |
| Recall | Mengukur kemampuan model menemukan kelas aktual |
| F1-Score | Menggabungkan Precision dan Recall |
| Confusion Matrix | Memperlihatkan distribusi prediksi benar dan salah |
| Inference Time | Mengukur waktu yang dibutuhkan untuk prediksi |

Hasil evaluasi dan visualisasi dapat dilihat pada direktori `results/` apabila file hasil eksperimen sudah ditambahkan ke repository.

## 📦 Ekspor Model ONNX

Model juga dapat diekspor ke format ONNX untuk mendukung interoperabilitas dan penggunaan pada lingkungan inferensi yang mendukung ONNX Runtime.

Contoh perintah ekspor:

```python
from ultralytics import YOLO

model = YOLO("laporan/yolov8n_cls_beans_best.pt")

model.export(format="onnx", imgsz=224)
```

Hasil ekspor akan menghasilkan file model ONNX yang dapat digunakan untuk pengujian inferensi.

## ⚠️ Catatan Penggunaan

- Gunakan gambar daun dengan pencahayaan yang cukup.
- Pastikan objek daun terlihat jelas.
- Hasil klasifikasi bergantung pada kualitas gambar dan kemampuan model.
- Nilai confidence merupakan tingkat keyakinan prediksi model, bukan kepastian diagnosis.
- Rekomendasi penanganan awal perlu divalidasi oleh ahli pertanian atau pihak yang kompeten.
- Jangan mengunggah data pribadi, kredensial, atau file sensitif ke repository publik.

## 👥 Kontributor

Proyek ini dikembangkan secara kolaboratif.

Nama 
| Rizqita Martha Amalia 240441100027
| Reva Pramaulidia 240441100131

## 📄 Lisensi

Proyek ini untuk memenuhi UAS Mata Kuliah Pengolahan Citra Digital 

---

**Developed using Python, PyTorch, Ultralytics YOLOv8n-CLS, and Streamlit.**
