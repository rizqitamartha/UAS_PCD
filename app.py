
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Identifikasi Penyakit Daun Kacang - YOLOv8n-cls",
    layout="wide"
)

# Parameter utama (disamakan dengan CONFIG di notebook)
MODEL_CANDIDATES = [
    Path("yolov8n_cls_beans_best.pt"),
]
IMGSZ = 224
CONF_THRESHOLD = 0.60
DEVICE = 0 if torch.cuda.is_available() else "cpu"

VALIDATION_NOTICE = (
    "CATATAN VALIDASI: Isi rekomendasi penanganan awal ini bersifat indikatif sebagai draf sistem "
    "dan WAJIB divalidasi dengan referensi pustaka agronomi resmi atau ahli/penyuluh pertanian "
    "sebelum digunakan sebagai panduan operasional di lapangan."
)

RECOMMENDATIONS = {
    "angular_leaf_spot": {
        "nama_indonesia": "Bercak Daun Bersudut (Angular Leaf Spot)",
        "deskripsi": (
            "Penyakit daun kacang yang umumnya disebabkan oleh jamur Pseudocercospora griseola. "
            "Penyakit ini berkembang cepat pada kondisi lembap dan suhu hangat."
        ),
        "gejala": [
            "Muncul bercak kecil berwarna cokelat keabu-abuan hingga gelap yang berbentuk menyudut karena dibatasi tulang daun.",
            "Pada tingkat lanjut, bercak menyatu menyebabkan daun menguning (klorosis), mengering, dan gugur lebih awal."
        ],
        "penanganan_awal": [
            "Buang dan musnahkan daun atau bagian tanaman yang terinfeksi berat agar spora tidak menyebar ke tanaman sehat.",
            "Atur jarak tanam dan pangkas gulma di sekitar lahan untuk memperbaiki sirkulasi udara dan menurunkan kelembapan mikro.",
            "Hindari penyiraman dari atas tajuk (overhead watering); lakukan penyiraman langsung ke area perakaran di pagi hari.",
            "Terapkan rotasi tanaman dengan komoditas non-legum (bukan famili kacang-kacangan) pada musim tanam berikutnya.",
            "Gunakan benih sehat bersertifikat bebas patogen dan pertimbangkan varietas kacang yang lebih tahan penyakit.",
            "Aplikasikan fungisida yang terdaftar secara tepat guna bila intensitas serangan melampaui ambang kendali, sesuai dosis label dan anjuran penyuluh pertanian."
        ]
    },
    "bean_rust": {
        "nama_indonesia": "Karat Daun Kacang (Bean Rust)",
        "deskripsi": (
            "Penyakit daun kacang yang umumnya disebabkan oleh jamur Uromyces appendiculatus. "
            "Spora karat mudah terbawa angin dan berkembang optimal saat daun sering basah oleh embun atau hujan."
        ),
        "gejala": [
            "Muncul bintil-bintil kecil (pustula) berwarna cokelat kemerahan seperti karat, terutama di permukaan bawah daun.",
            "Pustula sering dikelilingi lingkaran kuning pucat; jika parah, daun mengeriting, kering, dan rontok."
        ],
        "penanganan_awal": [
            "Segera pangkas dan buang daun yang terinfeksi secara hati-hati (masukkan ke kantong tertutup) agar spora karat tidak berhamburan tertiup angin.",
            "Atur jarak tanam yang cukup lapang untuk menjaga sirkulasi udara dan mempercepat pengeringan embun pada daun.",
            "Hindari penyiraman dari atas daun dan hindari bekerja di kebun saat kondisi daun masih basah.",
            "Lakukan sanitasi sisa tanaman pascapanen serta rotasi tanaman dengan tanaman non-inang minimal 1-2 musim.",
            "Pilih benih sehat dan tanam varietas tahan karat untuk pencegahan jangka panjang.",
            "Gunakan fungisida sesuai anjuran (misalnya berbahan aktif yang direkomendasikan untuk penyakit karat) hanya bila diperlukan dan mengikuti petunjuk label."
        ]
    },
    "healthy": {
        "nama_indonesia": "Daun Sehat (Healthy)",
        "deskripsi": (
            "Daun tidak menunjukkan gejala visual penyakit bercak daun bersudut maupun karat daun."
        ),
        "gejala": [
            "Permukaan daun hijau merata, segar, dan tidak ditemukan bercak menyudut maupun pustula karat."
        ],
        "penanganan_awal": [
            "Pertahankan pemantauan rutin pada permukaan atas dan bawah daun minimal 1-2 kali seminggu.",
            "Jaga jarak tanam, kebersihan gulma, dan sirkulasi udara di sekitar pertanaman agar kelembapan tetap terkendali.",
            "Siram tanaman di pangkal batang/perakaran (hindari membasahi daun di sore atau malam hari).",
            "Terapkan pemupukan berimbang, gunakan benih sehat/varietas tahan, dan rencanakan rotasi tanaman untuk mencegah serangan penyakit di musim berikutnya."
        ]
    }
}

@st.cache_resource
def load_yolo_model():
    """Memuat model sekali saja agar aplikasi responsif."""
    for path in MODEL_CANDIDATES:
        if path.exists():
            return YOLO(str(path)), str(path)
    raise FileNotFoundError(
        "Model best.pt tidak ditemukan. Pastikan Cell 3 dan Cell 7 sudah dijalankan."
    )

def predict_leaf(img_pil, model):
    img_rgb = img_pil.convert("RGB")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = model.predict(source=img_rgb, imgsz=IMGSZ, device=DEVICE, verbose=False)[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    top1_idx = int(res.probs.top1)
    pred_class = res.names[top1_idx]
    confidence = float(res.probs.top1conf)
    all_probs = {res.names[i]: float(res.probs.data[i]) for i in range(len(res.names))}

    return {
        "predicted_class": pred_class,
        "confidence": confidence,
        "inference_time_ms": (t1 - t0) * 1000.0,
        "all_probs": all_probs
    }

st.title("Sistem Identifikasi Penyakit Daun Kacang")
st.markdown(
    "Unggah foto daun kacang untuk mendeteksi kelas penyakit (**Angular Leaf Spot**, "
    "**Bean Rust**, atau **Healthy**) menggunakan model **YOLOv8n-cls** disertai rekomendasi penanganan awal."
)

try:
    model, loaded_model_path = load_yolo_model()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

with st.sidebar:
    st.header("Pengaturan & Info")
    threshold = st.slider(
        "Ambang Batas Confidence",
        min_value=0.10,
        max_value=0.95,
        value=CONF_THRESHOLD,
        step=0.05
    )
    st.caption(f"Model aktif: `{loaded_model_path}`")
    st.caption(f"Device: `{'GPU' if DEVICE == 0 else 'CPU'}` | Resolusi: `{IMGSZ}x{IMGSZ}`")

col_left, col_right = st.columns([1, 1.2], gap="large")

# Kumpulkan contoh gambar dari folder test jika tersedia
example_paths = {}
test_root = Path("dataset/test")
if test_root.exists():
    for cls_name in ["angular_leaf_spot", "bean_rust", "healthy"]:
        files = sorted((test_root / cls_name).glob("*.jpg"))
        if files:
            example_paths[cls_name] = files[0]

selected_image = None
image_caption = ""

with col_left:
    st.subheader("1. Input Citra Daun")
    input_mode = st.radio(
        "Pilih sumber gambar:",
        ["Unggah Foto Sendiri", "Gunakan Contoh Data Test"],
        horizontal=True
    )

    if input_mode == "Unggah Foto Sendiri":
        uploaded = st.file_uploader("Pilih file gambar (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            selected_image = Image.open(uploaded)
            image_caption = f"File diunggah: {uploaded.name}"
    else:
        if example_paths:
            chosen_cls = st.selectbox("Pilih contoh kelas:", list(example_paths.keys()))
            selected_image = Image.open(example_paths[chosen_cls])
            image_caption = f"Contoh data test: {chosen_cls}"
        else:
            st.info("Folder dataset/test tidak ditemukan. Silakan gunakan mode unggah foto.")

    if selected_image is not None:
        st.image(selected_image, caption=image_caption, width=380)

with col_right:
    st.subheader("2. Hasil Identifikasi & Rekomendasi")
    if selected_image is None:
        st.info("Silakan unggah atau pilih contoh foto daun kacang di panel kiri.")
    else:
        if st.button("Identifikasi Penyakit", type="primary"):
            with st.spinner("Menganalisis citra daun..."):
                result = predict_leaf(selected_image, model)

            cls = result["predicted_class"]
            conf = result["confidence"]
            inf_ms = result["inference_time_ms"]
            info = RECOMMENDATIONS.get(cls)

            # Tampilkan metrik utama
            m1, m2, m3 = st.columns(3)
            m1.metric("Kelas Prediksi", cls)
            m2.metric("Confidence", f"{conf * 100:.2f}%")
            m3.metric("Waktu Inferensi", f"{inf_ms:.2f} ms")

            # Peringatan jika confidence < threshold
            
            # Distribusi probabilitas seluruh kelas
            st.markdown("**Probabilitas Seluruh Kelas:**")
            sorted_probs = sorted(
                result["all_probs"].items(),
                key=lambda x: x[1],
                reverse=True
            )

            for label_name, prob in sorted_probs:
                st.write(f"`{label_name}` — {prob * 100:.2f}%")
                st.progress(min(max(prob, 0.0), 1.0))

            st.divider()

            # Validasi berdasarkan ambang confidence
            if conf < threshold:
                st.warning(
                    f"Confidence prediksi hanya {conf * 100:.2f}%, "
                    f"di bawah ambang batas {threshold * 100:.0f}%."
                )

                st.error(
                    "Gambar belum dapat diidentifikasi dengan yakin "
                    "sebagai salah satu kelas daun kacang."
                )

                st.info(
                    "Silakan unggah foto daun kacang dengan pencahayaan "
                    "yang baik, fokus jelas, dan objek daun terlihat utuh."
                )

            else:
                # Tampilkan hasil dan rekomendasi jika confidence memenuhi batas
                st.success("Prediksi memenuhi ambang batas confidence.")

                if info:
                    st.markdown(f"### {info['nama_indonesia']}")
                    st.markdown(
                        f"**Deskripsi Singkat:**\n{info['deskripsi']}"
                    )

                    st.markdown("**Ciri / Gejala Umum:**")
                    for g in info["gejala"]:
                        st.markdown(f"- {g}")

                    st.markdown("**Rekomendasi Penanganan Awal:**")
                    for idx, step in enumerate(
                        info["penanganan_awal"], 1
                    ):
                        st.markdown(f"{idx}. {step}")

                    st.info(VALIDATION_NOTICE)

                else:
                    st.error(
                        f"Kelas `{cls}` belum terdaftar "
                        "pada kamus rekomendasi."
                    )

