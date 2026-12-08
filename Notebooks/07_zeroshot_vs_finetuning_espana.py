import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score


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


def calcular_metricas(y_true, y_mask, y_prob, antibioticos):
    filas = []
    for j, ab in enumerate(antibioticos):
        valido = y_mask[:, j] == 1
        yt = y_true[valido, j]
        yp = y_prob[valido, j]
        ypred = (yp >= 0.5).astype(int)

        auc = roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else np.nan
        acc = accuracy_score(yt, ypred) * 100

        # Very Major Error (VME): Real = Resistente (1), Predicho = Sensible (0)
        resistentes = yt == 1
        vme = ((ypred[resistentes] == 0).sum() / resistentes.sum() * 100) if resistentes.sum() > 0 else np.nan

        # Major Error (ME): Real = Sensible (0), Predicho = Resistente (1)
        sensibles = yt == 0
        me = ((ypred[sensibles] == 1).sum() / sensibles.sum() * 100) if sensibles.sum() > 0 else np.nan

        filas.append({
            "Antibiótico": ab,
            "N_eval": int(valido.sum()),
            "ROC-AUC": round(auc, 3),
            "Precisión (%)": round(acc, 1),
            "VME / Falsos Neg (%)": round(vme, 1),
            "ME / Falsos Pos (%)": round(me, 1)
        })
    return pd.DataFrame(filas)


def ejecutar_experimento_espana():
    fijar_semilla(42)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Ejecutando en dispositivo: {dispositivo}")

    # 1. Cargar matriz genómica mapeada (540 cepas) y etiquetas clínicas de España
    X = np.load("Datos/espana_540_X.npy")
    ids = pd.read_csv("Datos/espana_540_ids.csv", dtype={"genome_id": str})["genome_id"].tolist()
    df_meta = pd.read_csv("Datos/ecoli_espana_bvbrc.csv", dtype={"genome_id": str}).set_index("genome_id").loc[ids]

    ckpt = torch.load("modelos/modelo_antibiograma_5ab.pth", map_location="cpu", weights_only=False)
    antibioticos = ckpt.get("antibioticos", ["CIP", "CTX", "CTZ", "CXM", "GEN"])
    clave_pesos = next(
        (k for k in ["estado_modelo", "model_state_dict", "state_dict", "pesos", "modelo"] if k in ckpt),
        None
    ) or next(k for k, v in ckpt.items() if isinstance(v, dict))

    # Construir matriz Y (1=R, 0=S) y máscara de datos disponibles (1=presente, 0=NaN)
    Y = np.zeros((len(ids), len(antibioticos)), dtype=np.float32)
    M = np.zeros((len(ids), len(antibioticos)), dtype=np.float32)
    for j, ab in enumerate(antibioticos):
        for i, val in enumerate(df_meta[ab].values):
            if val == "R":
                Y[i, j] = 1.0
                M[i, j] = 1.0
            elif val == "S":
                Y[i, j] = 0.0
                M[i, j] = 1.0

    # Dividir España en 60% Adaptación (Train) y 40% Examen Clínico Independiente (Test)
    idx_train, idx_test = train_test_split(np.arange(len(ids)), test_size=0.40, random_state=42)
    X_train, Y_train, M_train = X[idx_train], Y[idx_train], M[idx_train]
    X_test, Y_test, M_test = X[idx_test], Y[idx_test], M[idx_test]
    print(f"Partición España -> Adaptación (Train): {len(idx_train)} cepas | Examen (Test): {len(idx_test)} cepas\n")

    # =========================================================================
    # EXPERIMENTO 1: ZERO-SHOT (Modelo entrenado en Reino Unido sin tocar nada)
    # =========================================================================
    modelo_zs = AntibiogramaVirtualAMR(X.shape[1], len(antibioticos)).to(dispositivo)
    modelo_zs.load_state_dict(ckpt[clave_pesos])
    modelo_zs.eval()

    with torch.no_grad():
        probs_zs = torch.sigmoid(modelo_zs(torch.tensor(X_test, device=dispositivo))).cpu().numpy()

    df_zs = calcular_metricas(Y_test, M_test, probs_zs, antibioticos)
    print("=" * 82)
    print("1. EVALUACIÓN ZERO-SHOT EN TEST ESPAÑA (Modelo UK original sin reentrenar)")
    print("=" * 82)
    print(df_zs.to_string(index=False))

    # =========================================================================
    # EXPERIMENTO 2: FINE-TUNING / TRANSFER LEARNING CON CEPAS ESPAÑOLAS
    # =========================================================================
    modelo_ft = AntibiogramaVirtualAMR(X.shape[1], len(antibioticos)).to(dispositivo)
    modelo_ft.load_state_dict(ckpt[clave_pesos])

    # Congelamos la primera capa oculta (patrones genómicos generales) y adaptamos
    # la segunda capa oculta + cabeza clínica a la epidemiología española
    for nombre_param, param in modelo_ft.named_parameters():
        if nombre_param.startswith("extractor_genomico.0") or nombre_param.startswith("extractor_genomico.1"):
            param.requires_grad = False

    ds_train = TensorDataset(
        torch.tensor(X_train),
        torch.tensor(Y_train),
        torch.tensor(M_train)
    )
    loader_train = DataLoader(ds_train, batch_size=32, shuffle=True)

    optimizador = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, modelo_ft.parameters()),
        lr=1e-3,
        weight_decay=1e-2
    )
    criterio = nn.BCEWithLogitsLoss(reduction="none")

    modelo_ft.train()
    for epoca in range(25):
        for bx, by, bm in loader_train:
            bx, by, bm = bx.to(dispositivo), by.to(dispositivo), bm.to(dispositivo)
            optimizador.zero_grad()
            logits = modelo_ft(bx)
            perdida = (criterio(logits, by) * bm).sum() / bm.sum()
            perdida.backward()
            optimizador.step()

    modelo_ft.eval()
    with torch.no_grad():
        probs_ft = torch.sigmoid(modelo_ft(torch.tensor(X_test, device=dispositivo))).cpu().numpy()

    df_ft = calcular_metricas(Y_test, M_test, probs_ft, antibioticos)
    print("\n" + "=" * 82)
    print("2. EVALUACIÓN TRAS FINE-TUNING EN TEST ESPAÑA (Adaptado con cepas españolas)")
    print("=" * 82)
    print(df_ft.to_string(index=False))

    # Guardar el modelo adaptado a España
    torch.save({
        "estado_modelo": modelo_ft.state_dict(),
        "lista_genes": ckpt["lista_genes"],
        "antibioticos": antibioticos
    }, "modelos/modelo_antibiograma_espana_ft.pth")
    print("\n✅ Modelo adaptado guardado en: modelos/modelo_antibiograma_espana_ft.pth")


if __name__ == "__main__":
    ejecutar_experimento_espana()