import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

from fuzzy_logic_system import fuzzy_decision, get_mf_curves, RULES

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Gas Sensor Drift AI | Kelompok 12 ITK",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

ART = "artifacts"
CLASS_NAMES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
TRAIN_B = [1]
VAL_B = [2, 3]
TEST_B = [4, 5, 6, 7, 8, 9, 10]


# ==============================================================================
# FUNGSI PEMUATAN ARTEFAK & PREDIKSI (CACHED)
# ==============================================================================
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(f"{ART}/model_ga_pso_nn.keras")
    scaler = joblib.load(f"{ART}/scaler_gas.pkl")
    features_idx = np.load(f"{ART}/selected_features_idx.npy")
    return model, scaler, features_idx


@st.cache_data
def load_json_safe(filename):
    path = os.path.join(ART, filename)
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def load_and_predict(X_new: np.ndarray):
    """
    Pipeline inferensi hybrid:
    1. Scaling menggunakan MinMaxScaler yang di-fit pada Batch 1 (train)
    2. Seleksi fitur terbaik hasil Genetic Algorithm (GA)
    3. Klasifikasi 6 jenis gas menggunakan 1D-CNN hasil optimasi PSO
    4. Penghitungan confidence softmax & out-of-distribution (OOD) drift ratio
    """
    model, scaler, features_idx = load_artifacts()
    X_scaled = scaler.transform(X_new)
    X_ga = X_scaled[:, features_idx]
    X_cnn = X_ga.reshape(X_ga.shape[0], X_ga.shape[1], 1)

    y_pred_probs = model.predict(X_cnn, batch_size=1024, verbose=0)
    confidence = np.max(y_pred_probs, axis=1)
    # Proporsi fitur terpilih di luar rentang normalisasi [0, 1] (toleransi 5%)
    ood_ratio = np.mean((X_ga < -0.05) | (X_ga > 1.05), axis=1)
    return y_pred_probs, confidence, ood_ratio


def risk_badge_color(label: str) -> str:
    return {
        "Low": "🟢",
        "Medium": "🟡",
        "High": "🟠",
        "Critical": "🔴",
    }.get(label, "⚪")


# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
st.sidebar.title("🧪 Hybrid AI System")
st.sidebar.caption("Kelompok 12 • Kecerdasan Buatan (TE2514031)")

MENU = [
    "1. Project Overview",
    "2. Dataset Explorer",
    "3. GA Optimization",
    "4. PSO Optimization",
    "5. Neural Network",
    "6. Fuzzy Inference",
    "7. Prediction / Simulation",
    "8. Model Comparison",
]
page = st.sidebar.radio("Navigasi Halaman:", MENU)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Pipeline Sistem:**\n"
    "1. **Preprocessing:** Chronological Batch Split\n"
    "2. **GA:** Seleksi Sensor Tahan Drift\n"
    "3. **PSO:** Tuning Arsitektur 1D-CNN\n"
    "4. **1D-CNN:** Klasifikasi 6 Kelas Gas\n"
    "5. **Mamdani FIS:** Evaluasi Risiko Drift"
)

# Cek ketersediaan folder artifacts
if not os.path.exists(ART):
    st.error(
        f"Folder `{ART}/` tidak ditemukan. Pastikan seluruh file hasil training dari Notebook A–E "
        f"sudah diletakkan di dalam folder `{ART}/`."
    )
    st.stop()


# ==============================================================================
# HALAMAN 1: PROJECT OVERVIEW
# ==============================================================================
if page == "1. Project Overview":
    st.title("🧪 Gas Sensor Drift Detection and Classification")
    st.subheader("Hybrid Intelligent System: GA – PSO – 1D-CNN – Mamdani Fuzzy Logic")

    col1, col2 = st.columns([1.3, 1])
    with col1:
        st.markdown(
            """
            ### Latar Belakang Masalah (*Sensor Drift*)
            Array sensor gas kimia (*Metal-Oxide Semiconductor* / MOX) sering mengalami penurunan
            akurasi seiring waktu akibat penuaan material sensor, kontaminasi kimia, maupun
            perubahan suhu/kelembapan lingkungan. Fenomena pergeseran distribusi sinyal sensor
            terhadap waktu ini dikenal sebagai ***sensor drift***.

            Proyek ini membangun sistem kecerdasan buatan *hybrid* yang tidak hanya
            mengklasifikasikan jenis gas secara akurat, tetapi juga tahan terhadap degradasi
            lintas waktu serta mampu memberikan peringatan dini keandalan prediksi.
            """
        )
    with col2:
        st.info(
            """
            **Identitas Kelompok 12**
            - **Mata Kuliah:** Kecerdasan Buatan (TE2514031)
            - **Institusi:** Institut Teknologi Kalimantan (ITK)
            - **Dosen Pengampu:** Ir. Muhammad Ridho Dewanto, S.T., M.T.

            **Anggota Kelompok:**
            1. `04231055` – Muhammad Iskandar Yusuf
            2. `04221011` – Eri Syafrizal
            3. `04241014` – Atur Gideon Simanjuntak
            4. `04231071` – Nurlaila Ghanniya Anggraini
            """
        )

    st.markdown("---")
    st.markdown("### Arsitektur Sistem *Hybrid* Terintegrasi")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("1. Dataset UCI 224", "10 Batch", "13.910 Sampel • 128 Fitur")
    c2.metric("2. Genetic Algorithm", "Feature Selection", "Pilih Fitur Stabil Drift")
    c3.metric("3. PSO", "Hyperparameter", "5 Parameter 1D-CNN")
    c4.metric("4. 1D-CNN", "6 Kelas Gas", "Ethanol s.d. Toluene")
    c5.metric("5. Mamdani Fuzzy", "Drift Risk (0–100)", "4 Level Keputusan")

    st.graphviz_chart(
        """
        digraph G {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fillcolor="#F0F4F8", color="#2B6CB0", fontname="Arial"];
            edge [color="#4A5568"];

            A [label="Dataset UCI ID 224\n(128 Fitur, 10 Batch)"];
            B [label="Chronological Split\nTrain: B1 | Val: B2-3 | Test: B4-10"];
            C [label="Genetic Algorithm (GA)\nSeleksi Fitur Tahan Drift"];
            D [label="Particle Swarm Optimization\nOptimasi Hyperparameter 1D-CNN"];
            E [label="1D-CNN Classifier\nPrediksi 6 Kelas Gas + Confidence"];
            F [label="Mamdani Fuzzy Inference\nConfidence + OOD Ratio -> Drift Risk"];
            G [label="Streamlit Decision Dashboard"];

            A -> B -> C -> D -> E -> F -> G;
        }
        """
    )


# ==============================================================================
# HALAMAN 2: DATASET EXPLORER
# ==============================================================================
elif page == "2. Dataset Explorer":
    st.title("📊 Dataset Explorer: Gas Sensor Array Drift (UCI ID 224)")

    ds_sum = load_json_safe("dataset_summary.json")
    total_samples = ds_sum["total_samples"] if ds_sum else 13910
    missing_vals = ds_sum["missing_values"] if ds_sum else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sampel", f"{total_samples:,}")
    m2.metric("Jumlah Fitur", "128 Fitur", "16 Sensor × 8 Ekstraksi")
    m3.metric("Jumlah Kelas Gas", "6 Kelas", "Multiclass Classification")
    m4.metric("Missing Values", f"{missing_vals}", "Bersih (0 NaN)")

    st.markdown(
        """
        **Deskripsi Dataset:**
        Dataset dikumpulkan selama **36 bulan** menggunakan array 16 sensor gas kimia dan dibagi menjadi
        **10 batch kronologis**. Setiap sensor menghasilkan 8 fitur (2 fitur *steady-state* dan 6 fitur
        transien *Exponential Moving Average* / EMA), sehingga total terdapat **128 fitur numerik**.

        **Strategi Pembagian Data (Anti *Data Leakage*):**
        - **Training Set (Batch 1):** 445 sampel — digunakan untuk melatih bobot model & *fitting* `MinMaxScaler`.
        - **Validation Set (Batch 2–3):** 2.830 sampel — digunakan sebagai fungsi *fitness* GA, PSO, dan *Early Stopping*.
        - **Testing Set (Batch 4–10):** 10.635 sampel — data masa depan yang tidak pernah disentuh saat proses optimasi.
        """
    )

    col_left, col_right = st.columns(2)

    # Grafik 1: Jumlah sampel per batch
    with col_left:
        st.markdown("#### Jumlah Sampel per Batch Kronologis (Batch 1–10)")
        batch_counts = (
            {int(k): v for k, v in ds_sum["batch_counts"].items()}
            if ds_sum
            else {1: 445, 2: 1244, 3: 1586, 4: 161, 5: 197, 6: 2300, 7: 3613, 8: 294, 9: 470, 10: 3600}
        )
        batches = list(batch_counts.keys())
        counts = list(batch_counts.values())
        colors = ["#2B6CB0" if b == 1 else ("#DD6B20" if b in [2, 3] else "#38A169") for b in batches]

        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar([f"B{b}" for b in batches], counts, color=colors)
        ax.set_ylabel("Jumlah Sampel")
        ax.set_xlabel("Batch (Urutan Waktu)")
        ax.set_title("Biru: Train (B1) | Oranye: Val (B2-3) | Hijau: Test (B4-10)")
        plt.tight_layout()
        st.pyplot(fig)

    # Grafik 2: Distribusi kelas gas
    with col_right:
        st.markdown("#### Distribusi Total 6 Kelas Gas")
        class_counts = (
            ds_sum["class_counts_total"]
            if ds_sum
            else [2565, 2926, 1641, 1936, 3009, 1833]
        )
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar(CLASS_NAMES, class_counts, color="#4C51BF")
        ax.set_ylabel("Jumlah Sampel")
        ax.tick_params(axis="x", rotation=25)
        ax.set_title("Distribusi Kelas Gas pada Seluruh Dataset")
        plt.tight_layout()
        st.pyplot(fig)

    # Statistik & korelasi jika sample_gas_test.csv tersedia
    sample_csv_path = os.path.join(ART, "sample_gas_test.csv")
    if os.path.exists(sample_csv_path):
        st.markdown("---")
        st.markdown("#### Pratinjau Statistik & Korelasi Sampel Data Sensor")
        df_sample = pd.read_csv(sample_csv_path)
        st.dataframe(df_sample.iloc[:, :12].describe().round(3), use_container_width=True)


# ==============================================================================
# HALAMAN 3: GA OPTIMIZATION
# ==============================================================================
elif page == "3. GA Optimization":
    st.title("🧬 Genetic Algorithm (GA) – Feature Selection")
    ga_res = load_json_safe("ga_result.json")

    if ga_res is None:
        st.warning("File `artifacts/ga_result.json` belum ditemukan. Jalankan Notebook B terlebih dahulu.")
    else:
        p = ga_res["params"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fitur Terpilih", f"{ga_res['n_selected']} / 128", f"Reduksi {128 - ga_res['n_selected']} fitur")
        c2.metric("Best Fitness", f"{ga_res['best']:.4f}")
        c3.metric("Mean Fitness (3 Runs)", f"{ga_res['mean']:.4f}")
        c4.metric("Std Fitness", f"{ga_res['std']:.4f}")

        st.markdown(
            r"""
            **Desain Kromosom & Fungsi Fitness:**
            - **Representasi Kromosom:** Vektor biner sepanjang 128 bit (`1` = fitur sensor digunakan, `0` = dieliminasi).
            - **Fungsi Fitness:** $\text{Fitness} = \overline{\text{Acc}}_{\text{val (Batch 2\&3)}} - \alpha \cdot \frac{N_{\text{fitur}}}{128}$,
              sehingga GA memilih subset fitur yang tahan terhadap pergeseran distribusi awal (Batch 2–3) sekaligus ramping.
            """
        )

        col1, col2 = st.columns([1, 1.4])
        with col1:
            st.markdown("#### Parameter Genetic Algorithm")
            st.json(p)
            st.markdown("#### Hasil *Independent Runs*")
            df_runs = pd.DataFrame(
                {
                    "Run": [f"Run {i+1}" for i in range(len(ga_res["run_best_fitness"]))],
                    "Best Fitness": [round(x, 4) for x in ga_res["run_best_fitness"]],
                }
            )
            st.dataframe(df_runs, use_container_width=True, hide_index=True)

        with col2:
            st.markdown("#### Kurva Konvergensi GA (*Best-so-far Fitness*)")
            curves = np.array(ga_res["best_curves"])
            gens = np.arange(1, curves.shape[1] + 1)
            fig, ax = plt.subplots(figsize=(6.5, 4))
            for idx, c in enumerate(curves):
                ax.plot(gens, c, linestyle="--", alpha=0.5, label=f"Run {idx+1}")
            ax.plot(gens, curves.mean(axis=0), "k-o", linewidth=2, label="Mean Best-so-far")
            ax.set_xlabel("Generasi")
            ax.set_ylabel("Fitness")
            ax.set_title("Konvergensi GA Lintas Independent Runs")
            ax.legend()
            ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("---")
        col_sel, col_elim = st.columns(2)
        with col_sel:
            st.success(f"**Indeks Fitur Terpilih ({len(ga_res['selected_idx'])} fitur):**")
            st.code(str(ga_res["selected_idx"]), language="python")
        with col_elim:
            st.error(f"**Indeks Fitur Dieliminasi ({len(ga_res['eliminated_idx'])} fitur):**")
            st.code(str(ga_res["eliminated_idx"]), language="python")


# ==============================================================================
# HALAMAN 4: PSO OPTIMIZATION
# ==============================================================================
elif page == "4. PSO Optimization":
    st.title("🐝 Particle Swarm Optimization (PSO) – Hyperparameter Tuning")

    pso_d = load_json_safe("pso_result_D_GA_PSO.json")
    pso_c = load_json_safe("pso_result_C_PSO.json")

    if pso_d is None and pso_c is None:
        st.warning("File hasil PSO (`pso_result_D_GA_PSO.json`) belum ditemukan. Jalankan Notebook C & D terlebih dahulu.")
    else:
        choice = st.radio(
            "Pilih Skenario PSO yang Ditampilkan:",
            ["Model D: PSO pada Fitur Terpilih GA (Hybrid Utama)", "Model C: PSO pada Seluruh 128 Fitur"],
            horizontal=True,
        )
        pso_res = pso_d if "Model D" in choice and pso_d is not None else pso_c

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Global Best Fitness (1 - Val Acc)", f"{pso_res['best']:.4f}")
        c2.metric("Best Validation Accuracy", f"{1 - pso_res['best']:.4f}")
        c3.metric("Mean Fitness (3 Runs)", f"{pso_res['mean']:.4f}")
        c4.metric("Std Fitness", f"{pso_res['std']:.4f}")

        col1, col2 = st.columns([1, 1.4])
        with col1:
            st.markdown("#### Ruang Pencarian (*Search Space*)")
            df_space = pd.DataFrame(
                [
                    {"Hyperparameter": k, "Batas Bawah": v[0], "Batas Atas": v[1]}
                    for k, v in pso_res["search_space"].items()
                ]
            )
            st.dataframe(df_space, use_container_width=True, hide_index=True)

            st.markdown("#### Parameter Swarm")
            st.json(pso_res["swarm_params"])

        with col2:
            st.markdown("#### Kurva Konvergensi PSO (*Global Best*)")
            curves = np.array(pso_res["convergence_curves"])
            iters = np.arange(0, curves.shape[1])
            fig, ax = plt.subplots(figsize=(6.5, 4))
            for idx, c in enumerate(curves):
                ax.plot(iters, c, linestyle="--", alpha=0.5, label=f"Run {idx+1}")
            ax.plot(iters, curves.mean(axis=0), "k-o", linewidth=2, label="Mean Global Best")
            ax.set_xlabel("Iterasi")
            ax.set_ylabel("Fitness (1 - Val Accuracy)")
            ax.set_title(f"Konvergensi PSO ({pso_res['tag']})")
            ax.legend()
            ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("---")
        st.markdown("#### Konfigurasi *Hyperparameter* Terbaik (*Global Best*)")
        cfg = pso_res["best_config"]
        hc1, hc2, hc3, hc4, hc5 = st.columns(5)
        hc1.metric("Conv1D Filters", cfg["filters"])
        hc2.metric("Kernel Size", cfg["kernel"])
        hc3.metric("Dense Units", cfg["dense"])
        hc4.metric("Dropout Rate", cfg["dropout"])
        hc5.metric("Learning Rate", f"{cfg['lr']:.6f}")


# ==============================================================================
# HALAMAN 5: NEURAL NETWORK
# ==============================================================================
elif page == "5. Neural Network":
    st.title("🧠 Neural Network Classifier (1D-CNN)")

    res_d = load_json_safe("results_D_GA_PSO_NN.json")
    if res_d is None:
        st.warning("File `artifacts/results_D_GA_PSO_NN.json` belum ditemukan.")
    else:
        summ = res_d["summary"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test Accuracy", f"{summ['accuracy']['mean']:.4f}", f"± {summ['accuracy']['std']:.4f}")
        c2.metric("Macro F1-Score", f"{summ['f1_macro']['mean']:.4f}", f"± {summ['f1_macro']['std']:.4f}")
        c3.metric("Macro Precision", f"{summ['precision_macro']['mean']:.4f}")
        c4.metric("Macro Recall", f"{summ['recall_macro']['mean']:.4f}")
        c5.metric("Total Parameter", f"{res_d['n_params']:,}", f"{res_d['n_features']} fitur input")

        col1, col2 = st.columns([1.1, 1.3])
        with col1:
            st.markdown(
                """
                #### Mengapa Menggunakan 1D-CNN?
                - **Ekstraksi Pola Lokal Antar-Sensor:** Lapisan konvolusi 1D (`Conv1D`) mampu
                  menangkap korelasi lokal antar-fitur respons sensor gas yang berdekatan.
                - **Efisiensi Parameter:** Kombinasi `Conv1D` dan `MaxPooling1D` menekan jumlah
                  parameter dibandingkan MLP penuh pada 128 fitur, sehingga mengurangi risiko
                  *overfitting* pada data *training* Batch 1.
                - **Regularisasi:** Penggunaan `Dropout` dan `EarlyStopping` menjaga kemampuan
                  generalisasi pada batch uji masa depan (Batch 4–10).
                """
            )
            st.markdown("#### Struktur Lapisan Model Final")
            model, _, _ = load_artifacts()
            layer_rows = []
            for lyr in model.layers:
                layer_rows.append(
                    {
                        "Layer": lyr.name,
                        "Type": lyr.__class__.__name__,
                        "Output Shape": str(getattr(lyr, "output_shape", "-")),
                        "Params": lyr.count_params(),
                    }
                )
            st.dataframe(pd.DataFrame(layer_rows), use_container_width=True, hide_index=True)

        with col2:
            st.markdown("#### Performa Akurasi Lintas Waktu (Test Batch 4–10)")
            seeds_data = res_d["seeds"]
            batch_ids = [str(b) for b in TEST_B]
            fig, ax = plt.subplots(figsize=(6.5, 4))
            for sd in seeds_data:
                accs = [sd["per_batch_acc"][b] for b in batch_ids]
                ax.plot(TEST_B, accs, marker="o", alpha=0.6, label=f"Seed {sd['seed']}")
            mean_accs = [np.mean([sd["per_batch_acc"][b] for sd in seeds_data]) for b in batch_ids]
            ax.plot(TEST_B, mean_accs, "k-s", linewidth=2.2, label="Mean (3 Seeds)")
            ax.set_xlabel("Batch Uji (Urutan Waktu)")
            ax.set_ylabel("Accuracy")
            ax.set_ylim(0, 1.05)
            ax.set_title("Stabilitas Akurasi Model GA+PSO+1D-CNN pada Data Uji")
            ax.legend()
            ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("#### Detail Evaluasi per Seed (`FINAL_SEEDS = [42, 43, 44]`)")
        df_seeds = pd.DataFrame(
            [
                {
                    "Seed": s["seed"],
                    "Accuracy": round(s["accuracy"], 4),
                    "Macro Precision": round(s["precision_macro"], 4),
                    "Macro Recall": round(s["recall_macro"], 4),
                    "Macro F1-Score": round(s["f1_macro"], 4),
                    "Mean Batch Acc": round(s["mean_batch_acc"], 4),
                }
                for s in res_d["seeds"]
            ]
        )
        st.dataframe(df_seeds, use_container_width=True, hide_index=True)


# ==============================================================================
# HALAMAN 6: FUZZY INFERENCE
# ==============================================================================
elif page == "6. Fuzzy Inference":
    st.title("🎛️ Mamdani Fuzzy Inference System (Drift Risk Layer)")
    st.markdown(
        """
        Sistem *Fuzzy Logic* (tipe **Mamdani**, agregasi *min-max*, defuzzifikasi **centroid**)
        berfungsi sebagai lapisan pendukung keputusan (*decision-support layer*) untuk menilai
        seberapa andal hasil prediksi Neural Network saat menghadapi *sensor drift*:
        - **Input 1 (`confidence`):** Probabilitas maksimum *softmax* dari 1D-CNN ($0 - 1$).
        - **Input 2 (`ood_ratio`):** Proporsi fitur terpilih yang keluar dari rentang normalisasi data *train* $[0, 1]$ ($0 - 1$).
        - **Output (`drift_risk`):** Skor risiko *drift* ($0 - 100$) dengan 4 kategori: **Low, Medium, High, Critical**.
        """
    )

    # Plot 3 Membership Functions
    mf = get_mf_curves()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.3))
    configs = [
        ("Input 1: Confidence", mf["x"], mf["confidence"]),
        ("Input 2: Drift Indicator (OOD Ratio)", mf["x"], mf["ood"]),
        ("Output: Drift Risk Score (0–100)", mf["y"], mf["risk"]),
    ]
    for a, (title, xs, curves) in zip(ax, configs):
        for k, v in curves.items():
            a.plot(xs, v, linewidth=2, label=k)
        a.set_title(title)
        a.set_ylabel("Membership (μ)")
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    col_sim, col_rule = st.columns([1.1, 1])

    with col_sim:
        st.markdown("#### Simulator Interaktif Aturan Fuzzy")
        sim_conf = st.slider("Simulasi Confidence NN (0.0 – 1.0):", 0.0, 1.0, 0.85, 0.01)
        sim_ood = st.slider("Simulasi OOD / Drift Ratio (0.0 – 1.0):", 0.0, 1.0, 0.12, 0.01)

        dec = fuzzy_decision(sim_conf, sim_ood)
        badge = risk_badge_color(dec["label"])
        st.metric(
            "Skor Risiko Drift (Defuzzifikasi Centroid)",
            f"{dec['score']:.2f} / 100",
            f"{badge} Status Risiko: {dec['label']}",
        )
        st.markdown("**Aturan yang Aktif (*Fired Rules*):**")
        for rule_str, weight in dec["fired_rules"]:
            st.write(f"- `{rule_str}` → *firing strength* = **{weight}**")

    with col_rule:
        st.markdown("#### Basis Aturan Fuzzy (*9 Rule Base*)")
        df_rules = pd.DataFrame(RULES, columns=["Confidence", "Drift (OOD Ratio)", "Output Risk"])
        st.dataframe(df_rules, use_container_width=True, hide_index=True)

    # Ringkasan evaluasi fuzzy lintas batch dari Notebook E
    res_e = load_json_safe("results_E_GA_PSO_NN_FUZZY.json")
    if res_e and "fuzzy" in res_e:
        st.markdown("---")
        st.markdown("#### Validasi Empiris Fuzzy Risk pada Data Uji (Batch 4–10)")
        f_info = res_e["fuzzy"]
        fc1, fc2 = st.columns(2)
        fc1.metric("Akurasi pada Sampel Low/Medium Risk", f"{f_info['acc_low_medium']:.3f}")
        fc2.metric("Akurasi pada Sampel High/Critical Risk", f"{f_info['acc_high_critical']:.3f}")


# ==============================================================================
# HALAMAN 7: PREDICTION / SIMULATION
# ==============================================================================
elif page == "7. Prediction / Simulation":
    st.title("🔮 Prediction & Drift Risk Simulation")

    model, scaler, features_idx = load_artifacts()
    mode = st.radio(
        "Pilih Mode Input Data:",
        ["Simulasi Interaktif / Sampel Uji", "Upload File CSV (128 Fitur Sensor)"],
        horizontal=True,
    )

    if mode == "Simulasi Interaktif / Sampel Uji":
        sample_csv_path = os.path.join(ART, "sample_gas_test.csv")
        if os.path.exists(sample_csv_path):
            df_samples = pd.read_csv(sample_csv_path)
            row_idx = st.slider("Pilih Indeks Sampel dari `sample_gas_test.csv`:", 0, len(df_samples) - 1, 0)
            base_x = df_samples.iloc[row_idx].values[:128].astype(np.float32)
        else:
            st.info("File `sample_gas_test.csv` tidak ditemukan; menggunakan nilai tengah rentang sensor sebagai dasar simulasi.")
            base_x = ((scaler.data_min_ + scaler.data_max_) / 2.0).astype(np.float32)

        drift_factor = st.slider(
            "Tambahkan Simulasi Pergeseran Sensor (*Artificial Drift Offset*):",
            min_value=-0.5,
            max_value=1.5,
            value=0.0,
            step=0.05,
            help="Menggeser nilai mentah sensor relatif terhadap rentang data training untuk menguji respons OOD & Fuzzy Risk.",
        )

        # Terapkan pergeseran proporsional terhadap rentang training
        span = scaler.data_max_ - scaler.data_min_
        x_input = (base_x + drift_factor * span).reshape(1, 128)

        if st.button("Jalankan Prediksi Hybrid", type="primary"):
            probs, conf, ood = load_and_predict(x_input)
            pred_cls = int(np.argmax(probs[0]))
            dec = fuzzy_decision(conf[0], ood[0])
            badge = risk_badge_color(dec["label"])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prediksi Jenis Gas", CLASS_NAMES[pred_cls])
            c2.metric("Confidence NN", f"{conf[0]*100:.2f}%")
            c3.metric("OOD Drift Ratio", f"{ood[0]*100:.2f}%")
            c4.metric("Fuzzy Drift Risk", f"{dec['score']:.1f} / 100", f"{badge} {dec['label']}")

            col_p, col_r = st.columns([1.2, 1])
            with col_p:
                st.markdown("#### Distribusi Probabilitas 6 Kelas Gas")
                fig, ax = plt.subplots(figsize=(6, 3.5))
                ax.barh(CLASS_NAMES, probs[0], color="#3182CE")
                ax.set_xlim(0, 1.05)
                ax.set_xlabel("Probabilitas Softmax")
                plt.tight_layout()
                st.pyplot(fig)

            with col_r:
                st.markdown("#### Keputusan Sistem Fuzzy")
                if dec["label"] in ["High", "Critical"]:
                    st.error(
                        f"{badge} **Peringatan Risiko {dec['label']} ({dec['score']:.1f}/100):** "
                        "Terdeteksi indikasi *sensor drift* atau keyakinan model rendah. "
                        "Disarankan kalibrasi ulang sensor atau verifikasi manual."
                    )
                else:
                    st.success(
                        f"{badge} **Prediksi Andal ({dec['label']}, {dec['score']:.1f}/100):** "
                        "Sinyal sensor berada dalam batas normal dan klasifikasi memiliki keyakinan memadai."
                    )
                for r_str, w in dec["fired_rules"]:
                    st.caption(f"• {r_str} (firing = {w})")

    else:
        st.markdown("Unggah file `.csv` berisi **128 kolom fitur sensor mentah** (tanpa scaling).")
        uploaded = st.file_uploader("Pilih file CSV:", type=["csv"])
        if uploaded is not None:
            df_up = pd.read_csv(uploaded)
            if df_up.shape[1] < 128:
                st.error(f"Jumlah kolom CSV hanya {df_up.shape[1]}. Dibutuhkan minimal 128 kolom fitur sensor.")
            else:
                X_raw = df_up.iloc[:, :128].values.astype(np.float32)
                probs, conf, ood = load_and_predict(X_raw)
                pred_idx = np.argmax(probs, axis=1)
                decs = [fuzzy_decision(c, o) for c, o in zip(conf, ood)]

                df_out = pd.DataFrame(
                    {
                        "Sampel": np.arange(1, len(X_raw) + 1),
                        "Prediksi_Gas": [CLASS_NAMES[i] for i in pred_idx],
                        "Confidence": np.round(conf, 4),
                        "OOD_Ratio": np.round(ood, 4),
                        "Drift_Risk_Score": [round(d["score"], 2) for d in decs],
                        "Status_Risiko": [f"{risk_badge_color(d['label'])} {d['label']}" for d in decs],
                    }
                )
                st.success(f"Berhasil memproses {len(df_out)} sampel data sensor.")
                st.dataframe(df_out, use_container_width=True, hide_index=True)

                csv_bytes = df_out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Unduh Hasil Prediksi & Fuzzy Risk (CSV)",
                    data=csv_bytes,
                    file_name="hasil_prediksi_gas_kelompok12.csv",
                    mime="text/csv",
                )


# ==============================================================================
# HALAMAN 8: MODEL COMPARISON
# ==============================================================================
elif page == "8. Model Comparison":
    st.title("📈 Perbandingan Eksperimen Model (A – E)")

    model_names = ["A_baseline", "B_GA_NN", "C_PSO_NN", "D_GA_PSO_NN", "E_GA_PSO_NN_FUZZY"]
    rows = []
    curves = {}

    for name in model_names:
        res = load_json_safe(f"results_{name}.json")
        if res is not None:
            s = res["summary"]
            rows.append(
                {
                    "Model": name,
                    "Fitur": res["n_features"],
                    "Parameter": res["n_params"],
                    "Accuracy": f"{s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f}",
                    "Macro F1": f"{s['f1_macro']['mean']:.4f} ± {s['f1_macro']['std']:.4f}",
                    "Macro Precision": f"{s['precision_macro']['mean']:.4f}",
                    "Macro Recall": f"{s['recall_macro']['mean']:.4f}",
                    "Mean Batch Acc": f"{s['mean_batch_acc']['mean']:.4f}",
                }
            )
            curves[name] = [
                np.mean([sd["per_batch_acc"][str(b)] for sd in res["seeds"]]) for b in TEST_B
            ]

    if not rows:
        st.warning("File hasil evaluasi `results_*.json` belum ditemukan di folder `artifacts/`.")
    else:
        st.markdown("#### Tabel Perbandingan Performa pada Data Uji (Batch 4–10)")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("#### Grafik Ketahanan Terhadap *Sensor Drift* per Batch Uji (Batch 4–10)")
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        for name, acc_list in curves.items():
            if name == "E_GA_PSO_NN_FUZZY":
                continue  # Metrik NN model E identik dengan D, ditambah layer keputusan fuzzy
            ax.plot(TEST_B, acc_list, marker="o", linewidth=2, label=name)
        ax.set_xlabel("Batch Uji (Urutan Waktu)")
        ax.set_ylabel("Accuracy")
        ax.set_title("Perbandingan Akurasi Lintas Batch: Baseline vs GA vs PSO vs GA+PSO")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

        st.info(
            "**Catatan Arsitektur:** Model **E (`E_GA_PSO_NN_FUZZY`)** menggunakan mesin klasifikasi "
            "yang sama dengan Model **D (`D_GA_PSO_NN`)**, kemudian menambahkan **Mamdani Fuzzy Inference System** "
            "untuk mengidentifikasi prediksi berisiko tinggi akibat *sensor drift*."
        )
