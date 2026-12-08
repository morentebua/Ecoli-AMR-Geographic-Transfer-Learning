"""
Fine-tuning ponderado, calibración de umbrales clínicos y figuras.

Cambios respecto a la versión anterior:
  * Partición agrupada por ST (GroupShuffleSplit) para evitar fuga clonal
    entre desarrollo y test. Un brote con genomas casi idénticos repartido a
    ambos lados inflaba artificialmente la mejora del fine-tuning.
  * Intervalos de confianza al 95% por cluster bootstrap para AUC, VME y ME,
    más un bootstrap pareado de la diferencia de VME (zero-shot vs adaptado).
  * Checkpoint guardado con el esquema canónico de claves (amr_utils).
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amr_utils import (  # noqa: E402
    NOMBRES_LARGOS,
    bootstrap_metricas,
    cargar_checkpoint,
    construir_etiquetas,
    construir_modelo,
    diferencia_pareada_vme,
    fijar_semilla,
    grupos_clonales,
    guardar_checkpoint,
    particion_agrupada,
    resumen_particion,
)

SEMILLA = 42
N_BOOT = 2000


def encontrar_umbral_clinico(y_true, y_mask, y_prob, antibioticos, max_vme=0.05):
    """
    Busca en validación el umbral más alto que mantiene los Very Major Errors
    (falsos negativos) <= max_vme, maximizando especificidad.
    """
    umbrales = []
    for j in range(len(antibioticos)):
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

        if mejor_especificidad < 0:
            fpr, tpr, thrs = roc_curve(yt, yp)
            idx = np.argmax(tpr - fpr)
            mejor_u = float(np.clip(thrs[idx], 0.15, 0.75))

        umbrales.append(round(mejor_u, 2))
    return np.array(umbrales, dtype=np.float32)


def ejecutar_calibracion_y_graficos():
    fijar_semilla(SEMILLA)
    os.makedirs("Figuras", exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # 1. Datos españoles y checkpoint base UK
    # ------------------------------------------------------------------
    X = np.load("Datos/espana_540_X.npy")
    ids = pd.read_csv("Datos/espana_540_ids.csv", dtype={"genome_id": str})["genome_id"].tolist()
    df_meta = (
        pd.read_csv("Datos/ecoli_espana_bvbrc.csv", dtype={"genome_id": str})
        .set_index("genome_id")
        .loc[ids]
    )

    pesos_uk, lista_genes, antibioticos, _ = cargar_checkpoint("modelos/modelo_antibiograma_5ab.pth")
    Y, M = construir_etiquetas(df_meta, antibioticos)

    # ------------------------------------------------------------------
    # 2. Partición agrupada por clon (ST) — sin fuga clonal
    # ------------------------------------------------------------------
    grupos = grupos_clonales(df_meta, columna="mlst")
    idx_dev, idx_test = particion_agrupada(len(ids), grupos, test_size=0.40, semilla=SEMILLA)
    idx_subtrain, idx_val = particion_agrupada(
        len(idx_dev), grupos[idx_dev], test_size=0.20, semilla=SEMILLA
    )
    idx_subtrain, idx_val = idx_dev[idx_subtrain], idx_dev[idx_val]

    solapamiento = set(grupos[idx_dev]) & set(grupos[idx_test])
    assert not solapamiento, f"Fuga clonal: {len(solapamiento)} STs en desarrollo y test"

    print("=" * 92)
    print("PARTICIÓN AGRUPADA POR SECUENCIA TIPO (ST) — sin solapamiento clonal entre splits")
    print("=" * 92)
    for nombre, idx in [("Sub-train", idx_subtrain), ("Validación", idx_val), ("Test", idx_test)]:
        print(resumen_particion(nombre, idx, grupos, Y, M, antibioticos))
    print(f"  STs totales en la cohorte: {len(set(grupos))}")

    X_sub, Y_sub, M_sub = X[idx_subtrain], Y[idx_subtrain], M[idx_subtrain]
    X_val, Y_val, M_val = X[idx_val], Y[idx_val], M[idx_val]
    X_test, Y_test, M_test = X[idx_test], Y[idx_test], M[idx_test]
    grupos_test = grupos[idx_test]

    # ------------------------------------------------------------------
    # 3. Zero-shot (modelo UK, umbral estándar 0.50)
    # ------------------------------------------------------------------
    modelo_zs = construir_modelo(pesos_uk, X.shape[1], len(antibioticos), dispositivo)
    modelo_zs.eval()
    with torch.no_grad():
        probs_zs_test = torch.sigmoid(modelo_zs(torch.tensor(X_test, device=dispositivo))).cpu().numpy()

    umbrales_zs = np.full(len(antibioticos), 0.50, dtype=np.float32)

    # ------------------------------------------------------------------
    # 4. Fine-tuning ponderado
    # ------------------------------------------------------------------
    pos_weights = []
    for j in range(len(antibioticos)):
        validos = M_sub[:, j] == 1
        n_pos = (Y_sub[validos, j] == 1).sum()
        n_neg = (Y_sub[validos, j] == 0).sum()
        pos_weights.append(np.sqrt(max(n_neg / max(n_pos, 1), 1.0)))
    pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32, device=dispositivo)

    modelo_ft = construir_modelo(pesos_uk, X.shape[1], len(antibioticos), dispositivo)
    for nombre_param, param in modelo_ft.named_parameters():
        if nombre_param.startswith("extractor_genomico.0") or nombre_param.startswith("extractor_genomico.1"):
            param.requires_grad = False

    loader_sub = DataLoader(
        TensorDataset(torch.tensor(X_sub), torch.tensor(Y_sub), torch.tensor(M_sub)),
        batch_size=32,
        shuffle=True,
        drop_last=True,  # BatchNorm1d falla con batches de tamaño 1
    )
    optimizador = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, modelo_ft.parameters()), lr=1e-3, weight_decay=1e-2
    )
    criterio = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight_tensor)

    modelo_ft.train()
    for _ in range(30):
        for bx, by, bm in loader_sub:
            bx, by, bm = bx.to(dispositivo), by.to(dispositivo), bm.to(dispositivo)
            optimizador.zero_grad()
            perdida = (criterio(modelo_ft(bx), by) * bm).sum() / bm.sum()
            perdida.backward()
            optimizador.step()

    modelo_ft.eval()
    with torch.no_grad():
        probs_ft_val = torch.sigmoid(modelo_ft(torch.tensor(X_val, device=dispositivo))).cpu().numpy()
        probs_ft_test = torch.sigmoid(modelo_ft(torch.tensor(X_test, device=dispositivo))).cpu().numpy()

    umbrales_clinicos = encontrar_umbral_clinico(Y_val, M_val, probs_ft_val, antibioticos, max_vme=0.05)

    # ------------------------------------------------------------------
    # 5. Resultados con IC95 (cluster bootstrap sobre STs del test)
    # ------------------------------------------------------------------
    pd.set_option("display.width", 200)

    df_zs = bootstrap_metricas(
        Y_test, M_test, probs_zs_test, umbrales_zs, antibioticos,
        grupos=grupos_test, n_boot=N_BOOT, semilla=SEMILLA,
    )
    df_ft_cal = bootstrap_metricas(
        Y_test, M_test, probs_ft_test, umbrales_clinicos, antibioticos,
        grupos=grupos_test, n_boot=N_BOOT, semilla=SEMILLA,
    )
    df_delta = diferencia_pareada_vme(
        Y_test, M_test, probs_zs_test, umbrales_zs, probs_ft_test, umbrales_clinicos,
        antibioticos, grupos=grupos_test, n_boot=N_BOOT, semilla=SEMILLA,
    )

    n_test = len(idx_test)
    print("\n" + "=" * 92)
    print(f"COHORTE CLÍNICA ESPAÑOLA INDEPENDIENTE (N = {n_test} cepas, {len(set(grupos_test))} STs)")
    print(f"IC95 por cluster bootstrap sobre STs ({N_BOOT} remuestreos)")
    print("=" * 92)
    print("\n[A] Modelo UK original (zero-shot, umbral 0.50):")
    print(df_zs.to_string(index=False))
    print("\n[B] Modelo adaptado a España (fine-tuning ponderado + umbral calibrado):")
    print(df_ft_cal.to_string(index=False))
    print("\n[C] Reducción de VME (B - A), bootstrap pareado sobre la misma cohorte:")
    print(df_delta.to_string(index=False))
    print("\n  'Significativo: sí' = el IC95 de la diferencia queda enteramente por debajo de 0.")

    os.makedirs("Resultados", exist_ok=True)
    df_zs.to_csv("Resultados/metricas_zeroshot_ic95.csv", index=False)
    df_ft_cal.to_csv("Resultados/metricas_finetuning_ic95.csv", index=False)
    df_delta.to_csv("Resultados/delta_vme_ic95.csv", index=False)

    guardar_checkpoint(
        "modelos/modelo_antibiograma_espana_calibrado.pth",
        modelo_ft,
        lista_genes,
        antibioticos,
        umbrales_clinicos,
    )

    # ------------------------------------------------------------------
    # FIGURA 1: curvas ROC comparativas
    # ------------------------------------------------------------------
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.3), dpi=300)

    for j, ab in enumerate(antibioticos):
        ax = axes[j]
        valido = M_test[:, j] == 1
        yt = Y_test[valido, j]

        fpr_zs, tpr_zs, _ = roc_curve(yt, probs_zs_test[valido, j])
        fpr_ft, tpr_ft, _ = roc_curve(yt, probs_ft_test[valido, j])
        auc_zs = roc_auc_score(yt, probs_zs_test[valido, j])
        auc_ft = roc_auc_score(yt, probs_ft_test[valido, j])

        ax.plot(fpr_zs, tpr_zs, linestyle="--", color="#d95f02", lw=2, label=f"UK Zero-Shot (AUC={auc_zs:.3f})")
        ax.plot(fpr_ft, tpr_ft, color="#1b9e77", lw=2.4, label=f"España FT (AUC={auc_ft:.3f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1)

        ax.set_title(NOMBRES_LARGOS[ab], fontsize=11, fontweight="bold")
        ax.set_xlabel("1 - Especificidad (Falsos Positivos)", fontsize=9)
        if j == 0:
            ax.set_ylabel("Sensibilidad (Verdaderos Positivos)", fontsize=10)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

    fig.suptitle(
        f"Generalización geográfica en Escherichia coli (España, N={n_test}, split por ST): "
        "modelo UK original vs. adaptación local",
        fontsize=13, fontweight="bold", y=1.03,
    )
    plt.tight_layout()
    plt.savefig("Figuras/resultados_roc_espana.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURA 2: VME con barras de error IC95
    # ------------------------------------------------------------------
    def _limites(df):
        centro = df["VME (%)"].values.astype(float)
        lo, hi = [], []
        for txt, c in zip(df["VME IC95"].values, centro):
            try:
                a, b = txt.strip("[]").split("–")
                lo.append(max(c - float(a), 0.0))
                hi.append(max(float(b) - c, 0.0))
            except Exception:
                lo.append(0.0)
                hi.append(0.0)
        return centro, np.vstack([lo, hi])

    vme_antes, err_antes = _limites(df_zs)
    vme_despues, err_despues = _limites(df_ft_cal)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    x = np.arange(len(antibioticos))
    ancho = 0.36

    barras1 = ax.bar(x - ancho / 2, vme_antes, ancho, yerr=err_antes, capsize=4,
                     label="Modelo UK original (zero-shot, u=0.50)", color="#d95f02", alpha=0.88,
                     error_kw={"lw": 1.1, "ecolor": "#5c3100"})
    barras2 = ax.bar(x + ancho / 2, vme_despues, ancho, yerr=err_despues, capsize=4,
                     label="Modelo España (fine-tuning + umbral clínico)", color="#1b9e77", alpha=0.92,
                     error_kw={"lw": 1.1, "ecolor": "#00402a"})

    ax.axhline(5.0, color="#7570b3", linestyle="--", lw=1.4, label="Objetivo de seguridad clínica (VME ≤ 5%)")
    ax.set_xticks(x)
    ax.set_xticklabels([NOMBRES_LARGOS[a] for a in antibioticos], fontsize=10, fontweight="bold")
    ax.set_ylabel("Very Major Errors — Falsos Negativos (%)", fontsize=11)
    ax.set_title(
        f"Impacto de la adaptación local en falsos negativos clínicos\n"
        f"(España, test independiente por ST, N={n_test}; barras = IC95 cluster bootstrap)",
        fontsize=12, fontweight="bold",
    )
    ax.set_ylim(0, float(np.nanmax(vme_antes + err_antes[1])) + 12)
    ax.legend(frameon=True, fontsize=9.5)

    for barras, color in [(barras1, "#a63603"), (barras2, "#006d2c")]:
        for bar in barras:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 9),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=9, fontweight="bold", color=color)

    plt.tight_layout()
    plt.savefig("Figuras/resultados_vme_espana.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\n✅ Figuras (300 DPI) y tablas con IC95 guardadas:")
    print("   -> Figuras/resultados_roc_espana.png")
    print("   -> Figuras/resultados_vme_espana.png")
    print("   -> Resultados/*.csv")


if __name__ == "__main__":
    ejecutar_calibracion_y_graficos()
