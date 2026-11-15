# fuzzy_logic_system.py
# Mamdani Fuzzy Inference System: Prediction Reliability / Sensor Drift Risk
# Input 1 : confidence  = probabilitas maksimum softmax NN (0-1)
# Input 2 : ood_ratio   = proporsi fitur terpilih yang keluar dari rentang train (indikator drift sensor, 0-1)
# Output  : drift_risk  (0-100) -> Low / Medium / High / Critical
import numpy as np

def trap(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= a).astype(float))
    right = np.where(d > c, (d - x) / (d - c + 1e-12), (x <= d).astype(float))
    return np.clip(np.minimum(np.minimum(left, 1.0), right), 0.0, 1.0)

def tri(x, a, b, c):
    return trap(x, a, b, b, c)

CONF_MF = {'Low': (0.0, 0.0, 0.4, 0.6), 'Medium': (0.4, 0.6, 0.6, 0.8), 'High': (0.6, 0.85, 1.0, 1.0)}
OOD_MF  = {'Low': (0.0, 0.0, 0.1, 0.3), 'Medium': (0.1, 0.35, 0.35, 0.6), 'High': (0.3, 0.6, 1.0, 1.0)}
RISK_MF = {'Low': (0, 0, 20, 40), 'Medium': (25, 45, 45, 65), 'High': (50, 70, 70, 85), 'Critical': (70, 90, 100, 100)}

# Rule base: (confidence, ood_ratio) -> risk
RULES = [
    ('High', 'Low', 'Low'), ('High', 'Medium', 'Medium'), ('High', 'High', 'High'),
    ('Medium', 'Low', 'Medium'), ('Medium', 'Medium', 'High'), ('Medium', 'High', 'Critical'),
    ('Low', 'Low', 'High'), ('Low', 'Medium', 'Critical'), ('Low', 'High', 'Critical'),
]
_Y = np.linspace(0, 100, 1001)
_OUT = {k: trap(_Y, *v) for k, v in RISK_MF.items()}

def fuzzify(confidence, ood_ratio):
    mc = {k: float(trap(confidence, *v)) for k, v in CONF_MF.items()}
    mo = {k: float(trap(ood_ratio, *v)) for k, v in OOD_MF.items()}
    return mc, mo

def fuzzy_decision(confidence, ood_ratio=0.0):
    """Return dict: score (0-100), label, fired_rules. Inferensi Mamdani (min-max), defuzzifikasi centroid."""
    confidence = float(np.clip(confidence, 0, 1)); ood_ratio = float(np.clip(ood_ratio, 0, 1))
    mc, mo = fuzzify(confidence, ood_ratio)
    agg = np.zeros_like(_Y); fired = []
    for c, o, r in RULES:
        w = min(mc[c], mo[o])
        if w > 0:
            fired.append((f"IF confidence={c} AND drift={o} THEN risk={r}", round(w, 3)))
            agg = np.maximum(agg, np.minimum(w, _OUT[r]))
    score = float((agg * _Y).sum() / agg.sum()) if agg.sum() > 0 else 50.0
    mem = {k: float(np.interp(score, _Y, v)) for k, v in _OUT.items()}
    return dict(score=score, label=max(mem, key=mem.get), fired_rules=fired)

def run_fuzzy_logic(confidence, ood_ratio=0.0):
    """Kompatibel dengan versi awal: mengembalikan skor risiko (0-100)."""
    return fuzzy_decision(confidence, ood_ratio)['score']

def get_mf_curves():
    """Data membership function untuk plot di Streamlit/notebook."""
    xs = np.linspace(0, 1, 201)
    return dict(x=xs, y=_Y, confidence={k: trap(xs, *v) for k, v in CONF_MF.items()},
                ood={k: trap(xs, *v) for k, v in OOD_MF.items()}, risk=_OUT)
