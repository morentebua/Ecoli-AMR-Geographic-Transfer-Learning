import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        "modelos/modelo_antibiograma_5ab.pth",
        map_location=device,
        weights_only=False
    )

    genes_modelo = checkpoint["lista_genes"]
    antibioticos = checkpoint["antibioticos"]
    umbrales = checkpoint["umbrales"]

    nombres_completos = {
        "CIP": "Ciprofloxacina (Fluoroquinolona)",
        "CTX": "Cefotaxima     (Cefalosporina 3ªG)",
        "CTZ": "Ceftazidima    (Cefalosporina 3ªG)",
        "CXM": "Cefuroxima     (Cefalosporina 2ªG)",
        "GEN": "Gentamicina    (Aminoglucósido)"
    }

    modelo = AntibiogramaVirtualAMR(
        num_genes=len(genes_modelo),
        num_antibioticos=len(antibioticos)
    ).to(device)
    modelo.load_state_dict(checkpoint["estado_red"])
    modelo.eval()

    df_feno = pd.read_csv("Datos/ecoli_fenotipos.csv")
    df_genes = pd.read_csv("Datos/ecoli_genes.csv").rename(columns={'Unnamed: 0': 'Isolate'})
    df_sub = df_feno[['Isolate'] + antibioticos].dropna(subset=antibioticos, how='all').copy()
    for ab in antibioticos:
        df_sub[ab] = df_sub[ab].map({'R': 1.0, 'S': 0.0}).fillna(-1.0)

    df_multi = pd.merge(df_sub, df_genes, on='Isolate', how='inner')
    X_multi = df_multi[genes_modelo].values.astype(np.float32)
    Y_multi = df_multi[antibioticos].values.astype(np.float32)
    ids_cepas = df_multi['Isolate'].values

    _, X_test, _, Y_test, _, ids_test = train_test_split(
        X_multi, Y_multi, ids_cepas,
        test_size=0.20,
        random_state=42,
        stratify=(Y_multi[:, 0] == 1)
    )

    casos_demo = [
        (12, "AISLADO A — Cepa sensible estándar"),
        (0,  "AISLADO B — Resistencia selectiva (Fluoroquinolona + Aminoglucósido)"),
        (2,  "AISLADO C — Cepa hospitalaria multirresistente (Perfil BLEE)")
    ]

    print("\n" + "=" * 78)
    print("   ANTIBIOGRAMA VIRTUAL GENÓMICO (IA) — ESCHERICHIA COLI")
    print("=" * 78)

    for idx, titulo in casos_demo:
        tensor_cepa = torch.tensor(X_test[idx], dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            probs = torch.sigmoid(modelo(tensor_cepa)).squeeze(0).cpu().numpy()

        print(f"\n📋 {titulo}")
        print(f"   ID Muestra (ENA): {ids_test[idx]} | Genes accesorios detectados: {int(X_test[idx].sum())}")
        print("-" * 78)
        print(f"   {'ANTIBIÓTICO':<36} | {'RIESGO IA':<9} | {'VEREDICTO IA':<14} | {'LAB REAL'}")
        print("-" * 78)

        for i, ab in enumerate(antibioticos):
            es_resistente_ia = probs[i] >= umbrales[ab]
            veredicto = "🔴 RESISTENTE" if es_resistente_ia else "🟢 SENSIBLE"
            real_val = Y_test[idx, i]
            lab_real = "RESISTENTE" if real_val == 1 else ("SENSIBLE" if real_val == 0 else "N/D")
            print(f"   {nombres_completos[ab]:<36} | {probs[i]*100:6.1f} %  | {veredicto:<13} | {lab_real}")

    print("\n" + "=" * 78 + "\n")


if __name__ == "__main__":
    main()