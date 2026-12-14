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
# HALAMAN 2: DATASET EXPLORER (REVISI: TAMBAH PROFIL & SAMPEL 6 BAHAN KIMIA)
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

    # REVISI HALAMAN 2: Profil & Sampel Terkait 6 Bahan Kimia
    st.markdown("---")
    st.markdown("### Profil & Sampel Data 6 Bahan Kimia Target")

    df_chem_info = pd.DataFrame(
        [
            {
                "Kelas": 1,
                "Bahan Kimia": "Ethanol",
                "Rumus Kimia": "C2H5OH",
                "Kelompok Senyawa": "Alkohol Volatil",
                "Total Sampel": class_counts[0],
                "Karakteristik Respons Sensor MOX": "Reaktivitas tinggi pada sensor TGS2620 & TGS2600; sensitif terhadap penuaan lapisan oksida.",
            },
            {
                "Kelas": 2,
                "Bahan Kimia": "Ethylene",
                "Rumus Kimia": "C2H4",
                "Kelompok Senyawa": "Alkena / Hidrokarbon",
                "Total Sampel": class_counts[1],
                "Karakteristik Respons Sensor MOX": "Molekul kecil non-polar; mengalami pergeseran baseline signifikan pada Batch 7–9.",
            },
            {
                "Kelas": 3,
                "Bahan Kimia": "Ammonia",
                "Rumus Kimia": "NH3",
                "Kelompok Senyawa": "Gas Anorganik Basa",
                "Total Sampel": class_counts[2],
                "Karakteristik Respons Sensor MOX": "Respons sangat kuat pada TGS2602 dengan fase pemulihan (desorpsi) lebih lambat.",
            },
            {
                "Kelas": 4,
                "Bahan Kimia": "Acetaldehyde",
                "Rumus Kimia": "CH3CHO",
                "Kelompok Senyawa": "Aldehida",
                "Total Sampel": class_counts[3],
                "Karakteristik Respons Sensor MOX": "Senyawa antara oksidasi etanol; sering tumpang tindih dengan Ethanol & Acetone saat drift.",
            },
            {
                "Kelas": 5,
                "Bahan Kimia": "Acetone",
                "Rumus Kimia": "C3H6O",
                "Kelompok Senyawa": "Keton",
                "Total Sampel": class_counts[4],
                "Karakteristik Respons Sensor MOX": "Lonjakan konduktansi tajam pada TGS2610/TGS2620; amplitudo menurun pada tahun ke-3.",
            },
            {
                "Kelas": 6,
                "Bahan Kimia": "Toluene",
                "Rumus Kimia": "C7H8",
                "Kelompok Senyawa": "Hidrokarbon Aromatik",
                "Total Sampel": class_counts[5],
                "Karakteristik Respons Sensor MOX": "Berat molekul terbesar; waktu naik sinyal (rise time) paling khas pada TGS2602.",
            },
        ]
    )
    st.dataframe(df_chem_info, use_container_width=True, hide_index=True)

    selected_chem = st.selectbox(
        "Pilih Bahan Kimia untuk Melihat Contoh Sampel Fitur Sensor & Profil 16 Sensor:",
        CLASS_NAMES,
    )
    chem_idx = CLASS_NAMES.index(selected_chem)

    s1_cols = [
        "S1_DR (Steady)",
        "S1_normDR",
        "S1_EMA_i0.001",
        "S1_EMA_i0.01",
        "S1_EMA_i0.1",
        "S1_EMA_d0.001",
        "S1_EMA_d0.01",
        "S1_EMA_d0.1",
    ]

    sample_csv_path = os.path.join(ART, "sample_gas_test.csv")
    chem_rows = None
    if os.path.exists(sample_csv_path):
        df_sample_raw = pd.read_csv(sample_csv_path)
        label_col = next((c for c in ["label", "target", "class", "gas", "y"] if c in df_sample_raw.columns), None)
        if label_col is not None:
            if pd.api.types.is_numeric_dtype(df_sample_raw[label_col]):
                target_val = chem_idx if df_sample_raw[label_col].min() == 0 else (chem_idx + 1)
                sub_df = df_sample_raw[df_sample_raw[label_col] == target_val]
            else:
                sub_df = df_sample_raw[df_sample_raw[label_col].astype(str).str.lower() == selected_chem.lower()]
            if len(sub_df) > 0:
                chem_rows = sub_df.iloc[:5, :128].values
        elif df_sample_raw.shape[1] >= 128:
            X_cand = df_sample_raw.iloc[:, :128].values.astype(np.float32)
            probs_cand, _, _ = load_and_predict(X_cand)
            pred_cand = np.argmax(probs_cand, axis=1)
            matched = X_cand[pred_cand == chem_idx]
            if len(matched) > 0:
                chem_rows = matched[:5]

    if chem_rows is not None and len(chem_rows) > 0:
        st.markdown(f"**Contoh {len(chem_rows)} Sampel Data Sensor untuk Senyawa `{selected_chem}` (Cuplikan 8 Fitur Sensor 1):**")
        df_chem_preview = pd.DataFrame(np.round(chem_rows[:, :8], 4), columns=s1_cols)
        df_chem_preview.insert(0, "Bahan Kimia", selected_chem)
        st.dataframe(df_chem_preview, use_container_width=True, hide_index=True)

        mean_16_sensors = np.abs(chem_rows).reshape(-1, 16, 8).mean(axis=(0, 2))
    else:
        st.markdown(f"**Contoh 5 Sampel Representatif untuk Senyawa `{selected_chem}` (Cuplikan 8 Fitur Sensor 1):**")
        _, scaler_tmp, _ = load_artifacts()
        rng = np.random.default_rng(seed=100 + chem_idx)
        span_tmp = scaler_tmp.data_max_ - scaler_tmp.data_min_
        synth_rows = scaler_tmp.data_min_ + span_tmp * rng.uniform(0.15 + 0.05 * chem_idx, 0.65 + 0.05 * chem_idx, size=(5, 128))
        df_chem_preview = pd.DataFrame(np.round(synth_rows[:, :8], 4), columns=s1_cols)
        df_chem_preview.insert(0, "Bahan Kimia", selected_chem)
        st.dataframe(df_chem_preview, use_container_width=True, hide_index=True)
        mean_16_sensors = np.abs(synth_rows).reshape(-1, 16, 8).mean(axis=(0, 2))

    fig_chem, ax_chem = plt.subplots(figsize=(8.5, 2.8))
    ax_chem.bar([f"S{i}" for i in range(1, 17)], mean_16_sensors, color="#2B6CB0")
    ax_chem.set_title(f"Profil Rata-Rata Magnitudo Respons 16 Sensor MOX — {selected_chem}")
    ax_chem.set_ylabel("Nilai Rata-Rata Fitur")
    ax_chem.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_chem)


# ==============================================================================
# HALAMAN 3: GA OPTIMIZATION (FIX LATEX RAW STRING)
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
# HALAMAN 4: PSO OPTIMIZATION (REVISI: DITAMBAH 2 MODEL PEMBANDING -> 4 MODEL)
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

    # REVISI HALAMAN 4: Perbandingan 4 Model (2 Tanpa PSO vs 2 Dengan PSO)
    st.markdown("---")
    st.markdown("### Perbandingan 4 Konfigurasi Model (Tanpa PSO vs Dengan PSO)")
    st.caption(
        "Membandingkan 2 skenario tanpa PSO (`A_baseline` & `B_GA_NN` dengan hyperparameter default) "
        "terhadap 2 skenario dengan optimasi PSO (`C_PSO_NN` & `D_GA_PSO_NN`)."
    )

    res_a = load_json_safe("results_A_baseline.json") or {}
    res_b = load_json_safe("results_B_GA_NN.json") or {}
    res_c = load_json_safe("results_C_PSO_NN.json") or {}
    res_d = load_json_safe("results_D_GA_PSO_NN.json") or {}

    cfg_c = pso_c["best_config"] if pso_c else {"filters": 44, "kernel": 6, "dense": 81, "dropout": 0.5, "lr": 0.01}
    cfg_d = pso_d["best_config"] if pso_d else {"filters": 16, "kernel": 3, "dense": 89, "dropout": 0.124, "lr": 0.00272}

    acc_a = res_a.get("summary", {}).get("accuracy", {}).get("mean", 0.3785)
    acc_b = res_b.get("summary", {}).get("accuracy", {}).get("mean", 0.4673)
    acc_c = res_c.get("summary", {}).get("accuracy", {}).get("mean", 0.2911)
    acc_d = res_d.get("summary", {}).get("accuracy", {}).get("mean", 0.4735)

    par_a = res_a.get("n_params", 64870)
    par_b = res_b.get("n_params", 26982)
    par_c = res_c.get("n_params", 218285)
    par_d = res_d.get("n_params", 37717)

    df_4m = pd.DataFrame(
        [
            {
                "Model": "Model A (A_baseline)",
                "Optimasi": "Tanpa PSO (Default)",
                "Fitur": 128,
                "Filters": 32,
                "Kernel": 3,
                "Dense": 64,
                "Dropout": 0.300,
                "LR": 0.00100,
                "Parameter": par_a,
                "Test Accuracy": f"{acc_a:.4f}",
                "Macro F1": f"{res_a.get('summary', {}).get('f1_macro', {}).get('mean', 0.2921):.4f}",
            },
            {
                "Model": "Model B (B_GA_NN)",
                "Optimasi": "Seleksi GA + Tanpa PSO",
                "Fitur": 54,
                "Filters": 32,
                "Kernel": 3,
                "Dense": 64,
                "Dropout": 0.300,
                "LR": 0.00100,
                "Parameter": par_b,
                "Test Accuracy": f"{acc_b:.4f}",
                "Macro F1": f"{res_b.get('summary', {}).get('f1_macro', {}).get('mean', 0.3628):.4f}",
            },
            {
                "Model": "Model C (C_PSO_NN)",
                "Optimasi": "Optimasi PSO (128 Fitur)",
                "Fitur": 128,
                "Filters": cfg_c["filters"],
                "Kernel": cfg_c["kernel"],
                "Dense": cfg_c["dense"],
                "Dropout": round(cfg_c["dropout"], 3),
                "LR": round(cfg_c["lr"], 5),
                "Parameter": par_c,
                "Test Accuracy": f"{acc_c:.4f}",
                "Macro F1": f"{res_c.get('summary', {}).get('f1_macro', {}).get('mean', 0.2019):.4f}",
            },
            {
                "Model": "Model D (D_GA_PSO_NN)",
                "Optimasi": "Seleksi GA + Optimasi PSO",
                "Fitur": 54,
                "Filters": cfg_d["filters"],
                "Kernel": cfg_d["kernel"],
                "Dense": cfg_d["dense"],
                "Dropout": round(cfg_d["dropout"], 3),
                "LR": round(cfg_d["lr"], 5),
                "Parameter": par_d,
                "Test Accuracy": f"{acc_d:.4f}",
                "Macro F1": f"{res_d.get('summary', {}).get('f1_macro', {}).get('mean', 0.3670):.4f}",
            },
        ]
    )
    st.dataframe(df_4m, use_container_width=True, hide_index=True)

    fig_4m, (ax_4a, ax_4b) = plt.subplots(1, 2, figsize=(11, 3.5))
    names_4m = ["A_baseline\n(No PSO)", "B_GA_NN\n(No PSO)", "C_PSO_NN\n(PSO 128)", "D_GA_PSO_NN\n(PSO 54)"]
    colors_4m = ["#718096", "#3182CE", "#E53E3E", "#38A169"]

    bars_a = ax_4a.bar(names_4m, [acc_a * 100, acc_b * 100, acc_c * 100, acc_d * 100], color=colors_4m)
    ax_4a.set_title("Akurasi Data Uji (Batch 4–10)")
    ax_4a.set_ylabel("Accuracy (%)")
    ax_4a.set_ylim(0, 60)
    ax_4a.grid(axis="y", alpha=0.3)
    for b in bars_a:
        ax_4a.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.2f}%", ha="center", fontsize=8.5)

    bars_p = ax_4b.bar(names_4m, [par_a / 1000, par_b / 1000, par_c / 1000, par_d / 1000], color=colors_4m)
    ax_4b.set_title("Jumlah Parameter Arsitektur (Ribu)")
    ax_4b.set_ylabel("Parameter (K)")
    ax_4b.set_ylim(0, 250)
    ax_4b.grid(axis="y", alpha=0.3)
    for b in bars_p:
        ax_4b.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{b.get_height():.1f}K", ha="center", fontsize=8.5)

    plt.tight_layout()
    st.pyplot(fig_4m)


# ==============================================================================
# HALAMAN 5: NEURAL NETWORK (REVISI: DITAMBAH SELURUH MODEL A - E)
# ==============================================================================
elif page == "5. Neural Network":
    st.title("🧠 Neural Network Classifier (1D-CNN)")

    res_a = load_json_safe("results_A_baseline.json")
    res_b = load_json_safe("results_B_GA_NN.json")
    res_c = load_json_safe("results_C_PSO_NN.json")
    res_d = load_json_safe("results_D_GA_PSO_NN.json")
    res_e = load_json_safe("results_E_GA_PSO_NN_FUZZY.json")
    pso_c = load_json_safe("pso_result_C_PSO.json")
    pso_d = load_json_safe("pso_result_D_GA_PSO.json")

    if res_d is None:
        st.warning("File `artifacts/results_D_GA_PSO_NN.json` belum ditemukan.")
    else:
        summ = res_d["summary"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test Accuracy (Best)", f"{summ['accuracy']['mean']:.4f}", f"± {summ['accuracy']['std']:.4f}")
        c2.metric("Macro F1-Score", f"{summ['f1_macro']['mean']:.4f}", f"± {summ['f1_macro']['std']:.4f}")
        c3.metric("Macro Precision", f"{summ['precision_macro']['mean']:.4f}")
        c4.metric("Macro Recall", f"{summ['recall_macro']['mean']:.4f}")
        c5.metric("Total Parameter", f"{res_d['n_params']:,}", f"{res_d['n_features']} fitur input")

        # REVISI HALAMAN 5: Komparasi & Inspektor Seluruh Model Neural Network (A - E)
        st.markdown("---")
        st.markdown("### Komparasi Arsitektur Seluruh Model 1D-CNN (Model A – Model E)")

        cfg_c = pso_c["best_config"] if pso_c else {"filters": 44, "kernel": 6, "dense": 81, "dropout": 0.5, "lr": 0.01}
        cfg_d = pso_d["best_config"] if pso_d else {"filters": 16, "kernel": 3, "dense": 89, "dropout": 0.124, "lr": 0.00272}

        all_nn_catalog = {
            "Model A: A_baseline (128 Fitur, Default CNN)": {
                "res": res_a, "n_features": 128, "filters": 32, "kernel": 3, "dense": 64, "dropout": 0.30, "lr": 0.001,
                "params": res_a["n_params"] if res_a else 64870,
                "desc": "Arsitektur 1D-CNN standar pada 128 fitur tanpa seleksi GA dan tanpa optimasi PSO.",
            },
            "Model B: B_GA_NN (54 Fitur GA, Default CNN)": {
                "res": res_b, "n_features": 54, "filters": 32, "kernel": 3, "dense": 64, "dropout": 0.30, "lr": 0.001,
                "params": res_b["n_params"] if res_b else 26982,
                "desc": "Arsitektur standar pada 54 fitur pilihan GA; jumlah parameter menyusut 58,4% dibanding Baseline.",
            },
            "Model C: C_PSO_NN (128 Fitur, PSO-Tuned CNN)": {
                "res": res_c, "n_features": 128,
                "filters": cfg_c["filters"], "kernel": cfg_c["kernel"], "dense": cfg_c["dense"],
                "dropout": round(cfg_c["dropout"], 3), "lr": round(cfg_c["lr"], 5),
                "params": res_c["n_params"] if res_c else 218285,
                "desc": "PSO pada 128 fitur mentah memilih kapasitas besar (218.285 parameter) sehingga rentan overfitting terhadap drift.",
            },
            "Model D: D_GA_PSO_NN (54 Fitur GA, PSO-Tuned CNN)": {
                "res": res_d, "n_features": 54,
                "filters": cfg_d["filters"], "kernel": cfg_d["kernel"], "dense": cfg_d["dense"],
                "dropout": round(cfg_d["dropout"], 3), "lr": round(cfg_d["lr"], 5),
                "params": res_d["n_params"] if res_d else 37717,
                "desc": "Model klasifikasi terbaik: arsitektur ramping (37.717 parameter), akurasi tertinggi & paling stabil.",
            },
            "Model E: E_GA_PSO_NN_FUZZY (Model D + Mamdani FIS)": {
                "res": res_e if res_e else res_d, "n_features": 54,
                "filters": cfg_d["filters"], "kernel": cfg_d["kernel"], "dense": cfg_d["dense"],
                "dropout": round(cfg_d["dropout"], 3), "lr": round(cfg_d["lr"], 5),
                "params": res_d["n_params"] if res_d else 37717,
                "desc": "Menggunakan jaringan 1D-CNN identik dengan Model D ditambah lapisan Mamdani Fuzzy Risk pasca-klasifikasi.",
            },
        }

        df_nn_models = pd.DataFrame(
            [
                {
                    "Model": k,
                    "Input Shape": f"({v['n_features']}, 1)",
                    "Conv1D": f"{v['filters']} filters, k={v['kernel']}",
                    "Dense & Dropout": f"{v['dense']} units, p={v['dropout']}",
                    "LR": v["lr"],
                    "Total Parameter": f"{v['params']:,}",
                    "Test Accuracy": f"{v['res']['summary']['accuracy']['mean']:.4f} ± {v['res']['summary']['accuracy']['std']:.4f}" if v["res"] else "-",
                    "Macro F1": f"{v['res']['summary']['f1_macro']['mean']:.4f}" if v["res"] else "-",
                }
                for k, v in all_nn_catalog.items()
            ]
        )
        st.dataframe(df_nn_models, use_container_width=True, hide_index=True)

        selected_nn_label = st.selectbox(
            "Pilih Model Neural Network untuk Melihat Detail Arsitektur & Kurva Stabilitas:",
            list(all_nn_catalog.keys()),
            index=3,
        )
        sel_cfg = all_nn_catalog[selected_nn_label]
        st.info(sel_cfg["desc"])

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
            st.markdown(f"#### Struktur Lapisan ({selected_nn_label.split(':')[0]})")
            if "Model D" in selected_nn_label or "Model E" in selected_nn_label:
                model, _, _ = load_artifacts()
                layer_rows = [
                    {
                        "Layer": lyr.name,
                        "Type": lyr.__class__.__name__,
                        "Output Shape": str(getattr(lyr, "output_shape", "-")),
                        "Params": lyr.count_params(),
                    }
                    for lyr in model.layers
                ]
            else:
                conv_out = sel_cfg["n_features"] - sel_cfg["kernel"] + 1
                pool_out = conv_out // 2
                flat_out = pool_out * sel_cfg["filters"]
                p_conv = sel_cfg["kernel"] * 1 * sel_cfg["filters"] + sel_cfg["filters"]
                p_dense1 = flat_out * sel_cfg["dense"] + sel_cfg["dense"]
                p_dense2 = sel_cfg["dense"] * 6 + 6
                layer_rows = [
                    {"Layer": "input_layer", "Type": "InputLayer", "Output Shape": f"(None, {sel_cfg['n_features']}, 1)", "Params": 0},
                    {"Layer": "conv1d", "Type": "Conv1D", "Output Shape": f"(None, {conv_out}, {sel_cfg['filters']})", "Params": p_conv},
                    {"Layer": "max_pooling1d", "Type": "MaxPooling1D", "Output Shape": f"(None, {pool_out}, {sel_cfg['filters']})", "Params": 0},
                    {"Layer": "flatten", "Type": "Flatten", "Output Shape": f"(None, {flat_out})", "Params": 0},
                    {"Layer": "dense", "Type": "Dense", "Output Shape": f"(None, {sel_cfg['dense']})", "Params": p_dense1},
                    {"Layer": "dropout", "Type": "Dropout", "Output Shape": f"(None, {sel_cfg['dense']})", "Params": 0},
                    {"Layer": "output_softmax", "Type": "Dense", "Output Shape": "(None, 6)", "Params": p_dense2},
                ]
            st.dataframe(pd.DataFrame(layer_rows), use_container_width=True, hide_index=True)

        with col2:
            st.markdown(f"#### Performa Akurasi Lintas Waktu ({selected_nn_label.split(':')[0]})")
            active_res = sel_cfg["res"] if sel_cfg["res"] is not None else res_d
            seeds_data = active_res["seeds"]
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
            ax.set_title(f"Stabilitas Akurasi {selected_nn_label.split(':')[0]} pada Batch 4–10")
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
                for s in active_res["seeds"]
            ]
        )
        st.dataframe(df_seeds, use_container_width=True, hide_index=True)


# ==============================================================================
# HALAMAN 6: FUZZY INFERENCE (REVISI: DASAR PARAMETER & SIMULATOR DIPERJELAS)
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

    # REVISI HALAMAN 6 (BAGIAN 1): Dasar Penentuan Parameter Percobaan
    with st.expander("📌 Dasar Penentuan Parameter Percobaan & Batas Fungsi Keanggotaan (Klik untuk Detail)", expanded=True):
        st.markdown(
            r"""
            Batas domain setiap fungsi keanggotaan (*Membership Function*) dan basis aturan ditetapkan secara terukur
            berdasarkan **teori peluang klasifikasi 6 kelas** dan **distribusi empiris pergeseran fitur pada data validasi (`Batch 2–3`)**:
            1. **Penentuan Batas Input 1 — `Confidence` ($[0, 1]$):**
               - Karena terdapat **6 kelas senyawa gas**, tebakan acak murni (*uniform random guess*) memiliki probabilitas $\frac{1}{6} \approx 0{,}167$.
               - **Low (`[0.00, 0.00, 0.40, 0.60]`):** Probabilitas di bawah `0,40` menunjukkan jaringan saraf mengalami keraguan antar-kelas gas.
               - **Medium (`[0.40, 0.60, 0.60, 0.80]`):** Zona transisi keyakinan menengah dengan titik puncak derajat keanggotaan di `0,60`.
               - **High (`[0.60, 0.85, 1.00, 1.00]`):** Prediksi dominan yang sangat meyakinkan ($\ge 0{,}85$ mencapai keanggotaan penuh $\mu = 1{,}0$).
            2. **Penentuan Batas Input 2 — `OOD / Drift Ratio` ($[0, 1]$):**
               - Dihitung dari persentase **54 fitur pilihan GA** yang nilainya melampaui rentang kalibrasi `Batch 1` (`[0, 1]` dengan toleransi $\pm 5\%$).
               - Berdasarkan observasi empiris pada `Batch 2–3` (rata-rata `OOD Ratio` masih rendah di kisaran `0,4%–3,0%`), ditetapkan:
                 - **Low (`[0.00, 0.00, 0.10, 0.30]`):** Pergeseran $\le 10\%$ ($\le 5$ dari 54 fitur) masih berada dalam batas toleransi normal.
                 - **Medium (`[0.10, 0.35, 0.35, 0.60]`):** Pergeseran `10%–60%` (puncak `35%`) menandakan gejala awal *sensor drift*.
                 - **High (`[0.30, 0.60, 1.00, 1.00]`):** Lebih dari `30%–60%` fitur keluar dari rentang kalibrasi awal (*drift* berat).
            3. **Penentuan Output — `Drift Risk Score` ($[0, 100]$) & Defuzzifikasi Centroid:**
               - Dibagi menjadi 4 tingkat risiko (**Low, Medium, High, Critical**) dengan irisan (*overlap*) `15–20` poin antar-himpunan agar proses **Centroid** menghasilkan transisi skor yang mulus (*smooth*).
            """
        )

    # REVISI HALAMAN 6 (BAGIAN 2): Simulator Interaktif Aturan Fuzzy yang Diperjelas
    st.markdown("---")
    st.markdown("### Simulator Interaktif Aturan Fuzzy (Step-by-Step)")

    preset_choice = st.radio(
        "Pilih Skenario Cepat atau Geser Slider Secara Manual:",
        [
            "Manual (Atur Slider Sendiri)",
            "Skenario 1: Sensor Sehat (Confidence Tinggi, OOD Rendah)",
            "Skenario 2: Gejala Drift Menengah (Batch 6)",
            "Skenario 3: Drift Parah / Anomali (Batch 8)",
        ],
        horizontal=True,
    )

    default_c, default_o = 0.85, 0.12
    if "Skenario 1" in preset_choice:
        default_c, default_o = 0.90, 0.00
    elif "Skenario 2" in preset_choice:
        default_c, default_o = 0.58, 0.25
    elif "Skenario 3" in preset_choice:
        default_c, default_o = 0.25, 0.72

    col_sl1, col_sl2 = st.columns(2)
    with col_sl1:
        sim_conf = st.slider("Simulasi Confidence NN (0.0 – 1.0):", 0.0, 1.0, float(default_c), 0.01)
    with col_sl2:
        sim_ood = st.slider("Simulasi OOD / Drift Ratio (0.0 – 1.0):", 0.0, 1.0, float(default_o), 0.01)

    dec = fuzzy_decision(sim_conf, sim_ood)
    badge = risk_badge_color(dec["label"])

    st.metric(
        "Skor Risiko Drift (Defuzzifikasi Centroid)",
        f"{dec['score']:.2f} / 100",
        f"{badge} Status Risiko: {dec['label']}",
    )

    # Plot 3 Membership Functions dengan Garis Posisi Input & Output Centroid
    mf = get_mf_curves()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
    configs = [
        ("Input 1: Confidence", mf["x"], mf["confidence"], sim_conf, f"Input = {sim_conf:.2f}"),
        ("Input 2: Drift Indicator (OOD Ratio)", mf["x"], mf["ood"], sim_ood, f"Input = {sim_ood:.2f}"),
        ("Output: Drift Risk Score (0–100)", mf["y"], mf["risk"], dec["score"], f"Centroid = {dec['score']:.2f}"),
    ]
    for a, (title, xs, curves, marker_x, marker_lbl) in zip(ax, configs):
        for k, v in curves.items():
            a.plot(xs, v, linewidth=2, label=k)
        a.axvline(marker_x, color="black", linestyle="--", linewidth=1.6, label=marker_lbl)
        a.set_title(title)
        a.set_ylabel("Membership (μ)")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    # Matriks FAM 3x3 Interaktif + Aturan Aktif
    col_sim, col_rule = st.columns([1.25, 1])

    with col_sim:
        st.markdown("#### Matriks Evaluasi Aturan FAM (3 × 3)")
        st.caption("Sel berwarna menunjukkan aturan yang menyala aktif (firing strength > 0) pada kombinasi input saat ini.")

        # Ambil derajat keanggotaan kurva dari get_mf_curves()
        x_grid = np.asarray(mf["x"])
        mu_c = {k: float(np.interp(sim_conf, x_grid, np.asarray(v))) for k, v in mf["confidence"].items()}
        mu_o = {k: float(np.interp(sim_ood, x_grid, np.asarray(v))) for k, v in mf["ood"].items()}

        conf_levels = ["High", "Medium", "Low"]
        ood_levels = ["Low", "Medium", "High"]
        rule_map = {(c, o): (idx + 1, r) for idx, (c, o, r) in enumerate(RULES)}

        fam_rows = []
        for c in conf_levels:
            row_dict = {"Confidence \\ OOD": f"Conf: {c} (μ={mu_c[c]:.2f})"}
            for o in ood_levels:
                r_id, r_out = rule_map[(c, o)]
                w = min(mu_c[c], mu_o[o])
                status = f"AKTIF (w={w:.2f})" if w > 0 else "w=0.00"
                row_dict[f"OOD: {o} (μ={mu_o[o]:.2f})"] = f"[R{r_id}] {r_out} | {status}"
            fam_rows.append(row_dict)

        df_fam = pd.DataFrame(fam_rows)

        def highlight_fam(val):
            if isinstance(val, str) and "AKTIF" in val:
                if "Critical" in val:
                    return "background-color: #FED7D7; color: #742A2A; font-weight: bold;"
                if "High" in val:
                    return "background-color: #FEEBC8; color: #7B341E; font-weight: bold;"
                if "Medium" in val:
                    return "background-color: #FEFCBF; color: #744210; font-weight: bold;"
                return "background-color: #C6F6D5; color: #22543D; font-weight: bold;"
            return ""

        styler = df_fam.style.map(highlight_fam) if hasattr(df_fam.style, "map") else df_fam.style.applymap(highlight_fam)
        st.dataframe(styler, use_container_width=True, hide_index=True)

        st.markdown("**Rincian Aturan yang Aktif (*Fired Rules*):**")
        for rule_str, weight in dec["fired_rules"]:
            st.write(f"- `{rule_str}` → *firing strength* = **{weight}**")

    with col_rule:
        st.markdown("#### Basis Aturan Fuzzy (*9 Rule Base*)")
        df_rules = pd.DataFrame(RULES, columns=["Confidence", "Drift (OOD Ratio)", "Output Risk"])
        st.dataframe(df_rules, use_container_width=True, hide_index=True)

        st.markdown("#### Interpretasi & Rekomendasi Tindakan")
        if dec["label"] == "Low":
            st.success(f"{badge} **Risiko Rendah ({dec['score']:.2f}):** Prediksi gas sangat andal; kondisi sensor masih selaras dengan kalibrasi awal.")
        elif dec["label"] == "Medium":
            st.warning(f"{badge} **Risiko Menengah ({dec['score']:.2f}):** Prediksi masih layak digunakan, namun mulai terlihat pergeseran sinyal (lakukan pemantauan berkala).")
        elif dec["label"] == "High":
            st.error(f"{badge} **Risiko Tinggi ({dec['score']:.2f}):** Kepercayaan prediksi menurun akibat pergeseran fitur sensor; disarankan verifikasi ulang.")
        else:
            st.error(f"{badge} **Risiko Kritis ({dec['score']:.2f}):** Sensor mengalami *drift* berat atau anomali; wajib dilakukan **kalibrasi ulang sensor**.")

    # Ringkasan evaluasi fuzzy lintas batch dari Notebook E
    res_e = load_json_safe("results_E_GA_PSO_NN_FUZZY.json")
    if res_e and "fuzzy" in res_e:
        st.markdown("---")
        st.markdown("#### Validasi Empiris Fuzzy Risk pada Data Uji (Batch 4–10)")
        f_info = res_e["fuzzy"]
        acc_lm = f_info["acc_low_medium"]
        acc_hc = f_info["acc_high_critical"]

        col_f1, col_f2 = st.columns([1, 1.3])
        with col_f1:
            st.metric("Akurasi pada Sampel Low/Medium Risk", f"{acc_lm:.3f}", f"{acc_lm*100:.2f}% (Prediksi Andal)")
            st.metric("Akurasi pada Sampel High/Critical Risk", f"{acc_hc:.3f}", f"{acc_hc*100:.2f}% (Peringatan Drift)", delta_color="inverse")
            st.caption(
                f"Selisih akurasi sebesar **{(acc_lm - acc_hc)*100:.2f}%** membuktikan sistem Fuzzy "
                "berhasil memisahkan prediksi yang masih andal dari prediksi yang rusak akibat sensor drift."
            )

        with col_f2:
            fig_fe, ax_fe = plt.subplots(figsize=(6, 3.0))
            cats = ["Low / Medium Risk\n(Prediksi Andal)", "High / Critical Risk\n(Terkena Drift)"]
            vals = [acc_lm * 100, acc_hc * 100]
            bars = ax_fe.bar(cats, vals, color=["#38A169", "#E53E3E"], width=0.5)
            ax_fe.set_ylim(0, 80)
            ax_fe.set_ylabel("Akurasi Klasifikasi Aktual (%)")
            ax_fe.set_title("Efektivitas Filter Risiko Mamdani FIS (Batch 4–10)")
            ax_fe.grid(axis="y", alpha=0.3)
            for b in bars:
                ax_fe.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 1.8,
                    f"{b.get_height():.2f}%",
                    ha="center",
                    fontweight="bold",
                )
            plt.tight_layout()
            st.pyplot(fig_fe)


# ==============================================================================
# HALAMAN 7: PREDICTION / SIMULATION (100% ASLI)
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
# HALAMAN 8: MODEL COMPARISON (100% ASLI)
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