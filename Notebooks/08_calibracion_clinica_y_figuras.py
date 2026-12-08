import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score


def fijar_semilla(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AntibiogramaVirtualAMR(nn.Module):
    def __init__(self, num_genes, num_antibioticos=5):
        super().__init__()
        self.extractor_genomico = nn.Sequential(
            nn.Linear(num_genes, 384),
            nn.BatchNorm1d(384),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(384, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.cabeza_clinica = nn.Linear(128, num_antibioticos)

    def forward(self, x):
        return self.cabeza_clinica(self.extractor_genomico(x))


def encontrar_umbral_clinico(y_true, y_mask, y_prob, antibioticos, max_vme=0.05):
    """
    Busca en validación el umbral de probabilidad más alto que mantiene
    los Very Major Errors (falsos negativos) <= max_vme (5%).
    """
    umbrales = []
    for j, ab in enumerate(antibioticos):
        valido = y_mask[:, j] == 1
        yt = y_true[valido, j]
        yp = y_prob[valido, j]

        resistentes = yt == 1
        sensibles = yt == 0

        mejor_u = 0.50
        mejor_especificidad = -1.0

        for u in np.linspace(0.05, 0.85, 81):
            ypred = (yp >= u).astype(int)
            vme = (ypred[resistentes] == 0).mean() if resistentes.sum() > 0 else 0.0
            esp = (ypred[sensibles] == 0).mean() if sensibles.sum() > 0 else 0.0

            if vme <= max_vme and esp > mejor_especificidad:
                mejor_especificidad = esp
                mejor_u = float(u)

        # Si ningún umbral llega a <= 5% VME sin destruir especificidad, usamos el punto de Youden
        if mejor_especificidad < 0:
            fpr, tpr, thrs = roc_curve(yt, yp)
            idx = np.argmax(tpr - fpr)
            mejor_u = float(np.clip(thrs[idx], 0.15, 0.75))

        umbrales.append(round(mejor_u, 2))
    return np.array(umbrales, dtype=np.float32)


def evaluar_con_umbrales(y_true, y_mask, y_prob, umbrales, antibioticos):
    filas = []
    for j, ab in enumerate(antibioticos):
        valido = y_mask[:, j] == 1
        yt = y_true[valido, j]
        yp = y_prob[valido, j]
        u = umbrales[j]
        ypred = (yp >= u).astype(int)

        auc = roc_auc_score(yt, yp)
        acc = accuracy_score(yt, ypred) * 100

        resistentes = yt == 1
        sensibles = yt == 0
        vme = (ypred[resistentes] == 0).mean() * 100
        me = (ypred[sensibles] == 1).mean() * 100

        filas.append({
            "Antibiótico": ab,
            "Umbral": u,
            "ROC-AUC": round(auc, 3),
            "Precisión (%)": round(acc, 1),
            "VME / Falsos Neg (%)": round(vme, 1),
            "ME / Falsos Pos (%)": round(me, 1)
        })
    return pd.DataFrame(filas)


def ejecutar_calibracion_y_graficos():
    fijar_semilla(42)
    os.makedirs("Figuras", exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Cargar datos españoles y checkpoint original UK
    X = np.load("Datos/espana_540_X.npy")
    ids = pd.read_csv("Datos/espana_540_ids.csv", dtype={"genome_id": str})["genome_id"].tolist()
    df_meta = pd.read_csv("Datos/ecoli_espana_bvbrc.csv", dtype={"genome_id": str}).set_index("genome_id").loc[ids]

    ckpt = torch.load("modelos/modelo_antibiograma_5ab.pth", map_location="cpu", weights_only=False)
    antibioticos = ckpt.get("antibioticos", ["CIP", "CTX", "CTZ", "CXM", "GEN"])
    nombres_largos = {
        "CIP": "Ciprofloxacina (CIP)",
        "CTX": "Cefotaxima (CTX)",
        "CTZ": "Ceftazidima (CTZ)",
        "CXM": "Cefuroxima (CXM)",
        "GEN": "Gentamicina (GEN)"
    }
    clave_pesos = next(
        (k for k in ["estado_modelo", "model_state_dict", "state_dict", "pesos", "modelo"] if k in ckpt),
        None
    ) or next(k for k, v in ckpt.items() if isinstance(v, dict))

    Y = np.zeros((len(ids), len(antibioticos)), dtype=np.float32)
    M = np.zeros((len(ids), len(antibioticos)), dtype=np.float32)
    for j, ab in enumerate(antibioticos):
        for i, val in enumerate(df_meta[ab].values):
            if val == "R":
                Y[i, j], M[i, j] = 1.0, 1.0
            elif val == "S":
                Y[i, j], M[i, j] = 0.0, 1.0

    # Partición estricta: 60% Desarrollo (48% Sub-Train + 12% Validación) | 40% Test independiente
    idx_dev, idx_test = train_test_split(np.arange(len(ids)), test_size=0.40, random_state=42)
    idx_subtrain, idx_val = train_test_split(idx_dev, test_size=0.20, random_state=42)

    X_sub, Y_sub, M_sub = X[idx_subtrain], Y[idx_subtrain], M[idx_subtrain]
    X_val, Y_val, M_val = X[idx_val], Y[idx_val], M[idx_val]
    X_test, Y_test, M_test = X[idx_test], Y[idx_test], M[idx_test]

    # 2. Inferencia Zero-Shot (Modelo UK original con umbral estándar 0.50)
    modelo_zs = AntibiogramaVirtualAMR(X.shape[1], len(antibioticos)).to(dispositivo)
    modelo_zs.load_state_dict(ckpt[clave_pesos])
    modelo_zs.eval()
    with torch.no_grad():
        probs_zs_test = torch.sigmoid(modelo_zs(torch.tensor(X_test, device=dispositivo))).cpu().numpy()

    df_zs = evaluar_con_umbrales(Y_test, M_test, probs_zs_test, np.full(5, 0.50), antibioticos)

    # 3. Fine-Tuning ponderado (pos_weight para corregir Gentamicina y clases minoritarias)
    pos_weights = []
    for j in range(len(antibioticos)):
        validos = M_sub[:, j] == 1
        n_pos = (Y_sub[validos, j] == 1).sum()
        n_neg = (Y_sub[validos, j] == 0).sum()
        # Suavizamos con raíz cuadrada para no disparar en exceso los falsos positivos
        pw = np.sqrt(max(n_neg / max(n_pos, 1), 1.0))
        pos_weights.append(pw)
    pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32, device=dispositivo)

    modelo_ft = AntibiogramaVirtualAMR(X.shape[1], len(antibioticos)).to(dispositivo)
    modelo_ft.load_state_dict(ckpt[clave_pesos])

    for nombre_param, param in modelo_ft.named_parameters():
        if nombre_param.startswith("extractor_genomico.0") or nombre_param.startswith("extractor_genomico.1"):
            param.requires_grad = False

    loader_sub = DataLoader(
        TensorDataset(torch.tensor(X_sub), torch.tensor(Y_sub), torch.tensor(M_sub)),
        batch_size=32,
        shuffle=True
    )
    optimizador = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, modelo_ft.parameters()),
        lr=1e-3,
        weight_decay=1e-2
    )
    criterio = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight_tensor)

    modelo_ft.train()
    for _ in range(30):
        for bx, by, bm in loader_sub:
            bx, by, bm = bx.to(dispositivo), by.to(dispositivo), bm.to(dispositivo)
            optimizador.zero_grad()
            logits = modelo_ft(bx)
            perdida = (criterio(logits, by) * bm).sum() / bm.sum()
            perdida.backward()
            optimizador.step()

    modelo_ft.eval()
    with torch.no_grad():
        probs_ft_val = torch.sigmoid(modelo_ft(torch.tensor(X_val, device=dispositivo))).cpu().numpy()
        probs_ft_test = torch.sigmoid(modelo_ft(torch.tensor(X_test, device=dispositivo))).cpu().numpy()

    # Calibrar umbrales clínicos en Validación (nunca tocando Test)
    umbrales_clinicos = encontrar_umbral_clinico(Y_val, M_val, probs_ft_val, antibioticos, max_vme=0.05)
    df_ft_cal = evaluar_con_umbrales(Y_test, M_test, probs_ft_test, umbrales_clinicos, antibioticos)

    print("=" * 86)
    print("COMPARATIVA FINAL EN COHORTE CLÍNICA ESPAÑOLA INDEPENDIENTE (N = 216 CEPAS)")
    print("=" * 86)
    print("\n[A] Modelo UK Original (Zero-Shot, umbral estándar 0.50):")
    print(df_zs.to_string(index=False))
    print("\n[B] Modelo Adaptado a España (Fine-Tuning Ponderado + Umbral Clínico Calibrado):")
    print(df_ft_cal.to_string(index=False))

    # Guardar modelo definitivo calibrado
    torch.save({
        "estado_modelo": modelo_ft.state_dict(),
        "lista_genes": ckpt["lista_genes"],
        "antibioticos": antibioticos,
        "umbrales_clinicos": umbrales_clinicos.tolist()
    }, "modelos/modelo_antibiograma_espana_calibrado.pth")

    # =========================================================================
    # FIGURA 1: CURVAS ROC COMPARATIVAS (ZERO-SHOT UK vs FINE-TUNING ESPAÑA)
    # =========================================================================
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.3), dpi=300)

    for j, ab in enumerate(antibioticos):
        ax = axes[j]
        valido = M_test[:, j] == 1
        yt = Y_test[valido, j]

        fpr_zs, tpr_zs, _ = roc_curve(yt, probs_zs_test[valido, j])
        auc_zs = roc_auc_score(yt, probs_zs_test[valido, j])

        fpr_ft, tpr_ft, _ = roc_curve(yt, probs_ft_test[valido, j])
        auc_ft = roc_auc_score(yt, probs_ft_test[valido, j])

        ax.plot(fpr_zs, tpr_zs, linestyle="--", color="#d95f02", lw=2, label=f"UK Zero-Shot (AUC={auc_zs:.3f})")
        ax.plot(fpr_ft, tpr_ft, color="#1b9e77", lw=2.4, label=f"España FT (AUC={auc_ft:.3f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1)

        ax.set_title(nombres_largos[ab], fontsize=11, fontweight="bold")
        ax.set_xlabel("1 - Especificidad (Falsos Positivos)", fontsize=9)
        if j == 0:
            ax.set_ylabel("Sensibilidad (Verdaderos Positivos)", fontsize=10)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

    fig.suptitle(
        "Generalización Geográfica en Escherichia coli (España, N=216): Modelo UK Original vs. Adaptación Local",
        fontsize=13, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    plt.savefig("Figuras/resultados_roc_espana.png", dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIGURA 2: REDUCCIÓN DE VERY MAJOR ERRORS (FALSOS NEGATIVOS CLÍNICOS)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    x = np.arange(len(antibioticos))
    ancho = 0.36

    vme_antes = df_zs["VME / Falsos Neg (%)"].values
    vme_despues = df_ft_cal["VME / Falsos Neg (%)"].values

    barras1 = ax.bar(x - ancho / 2, vme_antes, ancho, label="Modelo UK Original (Zero-Shot, u=0.50)", color="#d95f02", alpha=0.88)
    barras2 = ax.bar(x + ancho / 2, vme_despues, ancho, label="Modelo España (Fine-Tuning + Umbral Clínico)", color="#1b9e77", alpha=0.92)

    ax.axhline(5.0, color="#7570b3", linestyle="--", lw=1.4, label="Objetivo de seguridad clínica (VME ≤ 5%)")
    ax.set_xticks(x)
    ax.set_xticklabels([nombres_largos[a] for a in antibioticos], fontsize=10, fontweight="bold")
    ax.set_ylabel("Very Major Errors — Falsos Negativos (%)", fontsize=11)
    ax.set_title("Impacto de la Adaptación Local en el Riesgo de Falsos Negativos Clínicos (España)", fontsize=12.5, fontweight="bold")
    ax.set_ylim(0, max(vme_antes) + 12)
    ax.legend(frameon=True, fontsize=9.5)

    for bar in barras1:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#a63603")
    for bar in barras2:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#006d2c")

    plt.tight_layout()
    plt.savefig("Figuras/resultados_vme_espana.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\n✅ Figuras guardadas en alta resolución (300 DPI):")
    print("   -> Figuras/resultados_roc_espana.png")
    print("   -> Figuras/resultados_vme_espana.png")


if __name__ == "__main__":
    ejecutar_calibracion_y_graficos()