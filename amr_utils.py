"""
Utilidades compartidas del pipeline AMR (modelo, carga de checkpoints,
particiones agrupadas por clon y métricas clínicas con bootstrap).

Centraliza lo que antes estaba duplicado entre 07, 08 y demo_hospital.py.
"""

import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

# Claves canónicas de los checkpoints. Las variantes antiguas se resuelven
# en cargar_checkpoint() para no romper los .pth ya generados.
CLAVE_PESOS = "estado_modelo"
CLAVE_GENES = "lista_genes"
CLAVE_ANTIBIOTICOS = "antibioticos"
CLAVE_UMBRALES = "umbrales_clinicos"

_ALIAS_PESOS = ["estado_modelo", "estado_red", "model_state_dict", "state_dict", "pesos", "modelo"]
_ALIAS_UMBRALES = ["umbrales_clinicos", "umbrales"]

ANTIBIOTICOS_POR_DEFECTO = ["CIP", "CTX", "CTZ", "CXM", "GEN"]

NOMBRES_LARGOS = {
    "CIP": "Ciprofloxacina (CIP)",
    "CTX": "Cefotaxima (CTX)",
    "CTZ": "Ceftazidima (CTZ)",
    "CXM": "Cefuroxima (CXM)",
    "GEN": "Gentamicina (GEN)",
}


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
            nn.Dropout(0.3),
        )
        self.cabeza_clinica = nn.Linear(128, num_antibioticos)

    def forward(self, x):
        return self.cabeza_clinica(self.extractor_genomico(x))


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def _resolver(ckpt, alias, obligatorio=True, descripcion=""):
    for clave in alias:
        if clave in ckpt:
            return ckpt[clave]
    if obligatorio:
        raise KeyError(
            f"El checkpoint no contiene {descripcion}. "
            f"Claves buscadas: {alias}. Claves presentes: {sorted(ckpt.keys())}"
        )
    return None


def cargar_checkpoint(ruta, map_location="cpu"):
    """
    Devuelve (pesos, lista_genes, antibioticos, umbrales) tolerando los
    nombres de clave antiguos ('estado_red', 'umbrales', ...).
    """
    ckpt = torch.load(ruta, map_location=map_location, weights_only=False)

    pesos = _resolver(ckpt, _ALIAS_PESOS, True, "los pesos del modelo")
    lista_genes = _resolver(ckpt, [CLAVE_GENES], True, "la lista de genes")
    antibioticos = ckpt.get(CLAVE_ANTIBIOTICOS, ANTIBIOTICOS_POR_DEFECTO)
    umbrales = _resolver(ckpt, _ALIAS_UMBRALES, False)

    # Los umbrales pueden venir como dict {AB: valor} o como lista ordenada.
    if isinstance(umbrales, dict):
        umbrales = np.array([float(umbrales[ab]) for ab in antibioticos], dtype=np.float32)
    elif umbrales is not None:
        umbrales = np.asarray(umbrales, dtype=np.float32)

    return pesos, lista_genes, list(antibioticos), umbrales


def guardar_checkpoint(ruta, modelo, lista_genes, antibioticos, umbrales=None):
    """Guarda siempre con el esquema canónico de claves."""
    payload = {
        CLAVE_PESOS: modelo.state_dict(),
        CLAVE_GENES: list(lista_genes),
        CLAVE_ANTIBIOTICOS: list(antibioticos),
    }
    if umbrales is not None:
        payload[CLAVE_UMBRALES] = np.asarray(umbrales, dtype=np.float32).tolist()
    torch.save(payload, ruta)


def construir_modelo(pesos, num_genes, num_antibioticos, dispositivo):
    modelo = AntibiogramaVirtualAMR(num_genes, num_antibioticos).to(dispositivo)
    modelo.load_state_dict(pesos)
    return modelo


# ---------------------------------------------------------------------------
# Etiquetas
# ---------------------------------------------------------------------------

def construir_etiquetas(df_meta, antibioticos):
    """
    Y = 1 (R) / 0 (S); M = 1 si hay fenotipo disponible, 0 si falta o es
    Intermediate. Los 'I' quedan fuera por diseño (ver README).
    """
    n = len(df_meta)
    Y = np.zeros((n, len(antibioticos)), dtype=np.float32)
    M = np.zeros((n, len(antibioticos)), dtype=np.float32)
    for j, ab in enumerate(antibioticos):
        if ab not in df_meta.columns:
            continue
        for i, val in enumerate(df_meta[ab].values):
            if val == "R":
                Y[i, j], M[i, j] = 1.0, 1.0
            elif val == "S":
                Y[i, j], M[i, j] = 0.0, 1.0
    return Y, M


# ---------------------------------------------------------------------------
# Particiones agrupadas por clon (evita fuga clonal entre train y test)
# ---------------------------------------------------------------------------

def grupos_clonales(df_meta, columna="mlst"):
    """
    Un grupo por secuencia tipo (ST). Cada aislado sin ST asignado forma su
    propio grupo, para no juntar artificialmente todos los desconocidos.

    Devuelve un array de strings alineado con las filas de df_meta.
    """
    if columna not in df_meta.columns:
        raise KeyError(
            f"No encuentro la columna '{columna}' en los metadatos. "
            f"Vuelve a ejecutar Notebooks/03_descarga_espana_bvbrc.py, que la descarga."
        )

    grupos = []
    for i, val in enumerate(df_meta[columna].values):
        if pd.isna(val) or str(val).strip() in ("", "nan", "None"):
            grupos.append(f"__sin_st_{i}")
        else:
            grupos.append(f"ST:{str(val).strip()}")
    return np.array(grupos, dtype=object)


def particion_agrupada(n, grupos, test_size, semilla=42):
    """
    Split que mantiene cada grupo clonal íntegramente a un solo lado.
    Devuelve (idx_a, idx_b) con len(idx_b) ≈ test_size * n.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=semilla)
    idx_a, idx_b = next(gss.split(np.arange(n), groups=grupos))
    return np.sort(idx_a), np.sort(idx_b)


def resumen_particion(nombre, idx, grupos, Y, M, antibioticos):
    """Línea de diagnóstico para verificar que no hay solapamiento clonal."""
    n_grupos = len(set(grupos[idx]))
    detalle = []
    for j, ab in enumerate(antibioticos):
        valido = M[idx, j] == 1
        n_r = int((Y[idx, j][valido] == 1).sum())
        detalle.append(f"{ab}:{n_r}/{int(valido.sum())}")
    return f"  {nombre:<12} n={len(idx):<4} STs={n_grupos:<4} R/evaluables -> " + "  ".join(detalle)


# ---------------------------------------------------------------------------
# Métricas clínicas y bootstrap
# ---------------------------------------------------------------------------

def _metricas_una(yt, yp, umbral):
    ypred = (yp >= umbral).astype(int)
    resistentes = yt == 1
    sensibles = yt == 0

    auc = roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else np.nan
    acc = accuracy_score(yt, ypred) * 100
    vme = (ypred[resistentes] == 0).mean() * 100 if resistentes.sum() > 0 else np.nan
    me = (ypred[sensibles] == 1).mean() * 100 if sensibles.sum() > 0 else np.nan
    return auc, acc, vme, me


def bootstrap_metricas(
    Y, M, probs, umbrales, antibioticos, grupos=None, n_boot=2000, semilla=42, alfa=0.05
):
    """
    IC percentil para ROC-AUC, precisión, VME y ME.

    Si se pasan `grupos`, el remuestreo es por clúster clonal (cluster
    bootstrap): se remuestrean STs completos, no aislados sueltos. Es lo
    correcto cuando los datos están agrupados, y da intervalos más anchos
    y más honestos que el bootstrap ingenuo.
    """
    rng = np.random.default_rng(semilla)
    n = Y.shape[0]

    if grupos is not None:
        grupos = np.asarray(grupos, dtype=object)
        etiquetas = np.unique(grupos)
        indices_por_grupo = {g: np.flatnonzero(grupos == g) for g in etiquetas}
    else:
        etiquetas = None

    filas = []
    for j, ab in enumerate(antibioticos):
        u = float(umbrales[j])
        valido = M[:, j] == 1
        yt_full = Y[valido, j]
        yp_full = probs[valido, j]
        n_eval = int(valido.sum())

        auc, acc, vme, me = _metricas_una(yt_full, yp_full, u)

        muestras = {"auc": [], "acc": [], "vme": [], "me": []}
        for _ in range(n_boot):
            if etiquetas is not None:
                elegidos = rng.choice(etiquetas, size=len(etiquetas), replace=True)
                idx = np.concatenate([indices_por_grupo[g] for g in elegidos])
            else:
                idx = rng.integers(0, n, size=n)

            sel = idx[M[idx, j] == 1]
            if sel.size < 5:
                continue
            yt_b = Y[sel, j]
            yp_b = probs[sel, j]
            if len(np.unique(yt_b)) < 2:
                continue

            a, c, v, m = _metricas_una(yt_b, yp_b, u)
            muestras["auc"].append(a)
            muestras["acc"].append(c)
            muestras["vme"].append(v)
            muestras["me"].append(m)

        def ic(clave):
            arr = np.array(muestras[clave], dtype=float)
            arr = arr[~np.isnan(arr)]
            if arr.size < 50:
                return (np.nan, np.nan)
            return (
                float(np.percentile(arr, 100 * alfa / 2)),
                float(np.percentile(arr, 100 * (1 - alfa / 2))),
            )

        auc_lo, auc_hi = ic("auc")
        acc_lo, acc_hi = ic("acc")
        vme_lo, vme_hi = ic("vme")
        me_lo, me_hi = ic("me")

        filas.append(
            {
                "Antibiótico": ab,
                "N_eval": n_eval,
                "N_R": int((yt_full == 1).sum()),
                "Umbral": round(u, 2),
                "ROC-AUC": round(auc, 3),
                "ROC-AUC IC95": f"[{auc_lo:.3f}–{auc_hi:.3f}]",
                "Precisión (%)": round(acc, 1),
                "VME (%)": round(vme, 1),
                "VME IC95": f"[{vme_lo:.1f}–{vme_hi:.1f}]",
                "ME (%)": round(me, 1),
                "ME IC95": f"[{me_lo:.1f}–{me_hi:.1f}]",
            }
        )

    return pd.DataFrame(filas)


def evaluar_con_umbrales(Y, M, probs, umbrales, antibioticos):
    """Versión sin bootstrap, para impresiones rápidas."""
    filas = []
    for j, ab in enumerate(antibioticos):
        valido = M[:, j] == 1
        auc, acc, vme, me = _metricas_una(Y[valido, j], probs[valido, j], float(umbrales[j]))
        filas.append(
            {
                "Antibiótico": ab,
                "N_eval": int(valido.sum()),
                "Umbral": round(float(umbrales[j]), 2),
                "ROC-AUC": round(auc, 3),
                "Precisión (%)": round(acc, 1),
                "VME / Falsos Neg (%)": round(vme, 1),
                "ME / Falsos Pos (%)": round(me, 1),
            }
        )
    return pd.DataFrame(filas)


def diferencia_pareada_vme(
    Y, M, probs_a, umbrales_a, probs_b, umbrales_b, antibioticos, grupos=None, n_boot=2000, semilla=42
):
    """
    IC95 de la diferencia de VME entre dos configuraciones sobre LA MISMA
    cohorte (bootstrap pareado). Es lo que hay que reportar para afirmar que
    la adaptación local reduce los falsos negativos: si el IC cruza el cero,
    la mejora no es distinguible del ruido.
    """
    rng = np.random.default_rng(semilla)
    n = Y.shape[0]

    if grupos is not None:
        grupos = np.asarray(grupos, dtype=object)
        etiquetas = np.unique(grupos)
        indices_por_grupo = {g: np.flatnonzero(grupos == g) for g in etiquetas}
    else:
        etiquetas = None

    filas = []
    for j, ab in enumerate(antibioticos):
        valido = M[:, j] == 1
        ua, ub = float(umbrales_a[j]), float(umbrales_b[j])
        _, _, vme_a, _ = _metricas_una(Y[valido, j], probs_a[valido, j], ua)
        _, _, vme_b, _ = _metricas_una(Y[valido, j], probs_b[valido, j], ub)

        difs = []
        for _ in range(n_boot):
            if etiquetas is not None:
                elegidos = rng.choice(etiquetas, size=len(etiquetas), replace=True)
                idx = np.concatenate([indices_por_grupo[g] for g in elegidos])
            else:
                idx = rng.integers(0, n, size=n)

            sel = idx[M[idx, j] == 1]
            res = sel[Y[sel, j] == 1]
            if res.size < 5:
                continue
            v_a = ((probs_a[res, j] >= ua).astype(int) == 0).mean() * 100
            v_b = ((probs_b[res, j] >= ub).astype(int) == 0).mean() * 100
            difs.append(v_b - v_a)

        arr = np.array(difs, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size < 50:
            lo = hi = np.nan
        else:
            lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

        filas.append(
            {
                "Antibiótico": ab,
                "VME A (%)": round(vme_a, 1),
                "VME B (%)": round(vme_b, 1),
                "Δ VME (B-A)": round(vme_b - vme_a, 1),
                "Δ IC95": f"[{lo:.1f}–{hi:.1f}]",
                "Significativo": "sí" if (not np.isnan(hi) and hi < 0) else "no",
            }
        )

    return pd.DataFrame(filas)
