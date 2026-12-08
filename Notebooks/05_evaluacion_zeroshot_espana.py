import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# 1. Definición exacta de tu arquitectura neuronal (con los nombres reales del checkpoint)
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
        caracteristicas = self.extractor_genomico(x)
        return self.cabeza_clinica(caracteristicas)


def reverse_complement(seq):
    tabla = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    return seq.translate(tabla)[::-1]


def extraer_kmeros(seq, k=21):
    seq = seq.upper()
    return {seq[i:i + k] for i in range(len(seq) - k + 1) if "N" not in seq[i:i + k]}


def construir_indice_referencia(ruta_fasta, lista_genes, k=21):
    print("1. Indexando k-meros (k=21) de los 10.506 genes de referencia...")
    seqs_ref = {}
    gen_actual = None
    buf = []

    with open(ruta_fasta, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea.startswith(">"):
                if gen_actual:
                    seqs_ref[gen_actual] = "".join(buf)
                gen_actual = linea[1:].strip()
                buf = []
            elif gen_actual:
                buf.append(linea)
        if gen_actual:
            seqs_ref[gen_actual] = "".join(buf)

    indice_genes = []
    for gen in lista_genes:
        s = seqs_ref.get(gen, "")
        if len(s) >= k:
            indice_genes.append(extraer_kmeros(s, k))
        else:
            indice_genes.append(set())

    return indice_genes


def mapear_genoma_a_vector(ruta_fna, indice_genes, k=21, umbral_cobertura=0.45):
    kmeros_cepa = set()
    buf = []
    with open(ruta_fna, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea.startswith(">"):
                if buf:
                    contig = "".join(buf)
                    kmeros_cepa.update(extraer_kmeros(contig, k))
                    kmeros_cepa.update(extraer_kmeros(reverse_complement(contig), k))
                buf = []
            else:
                buf.append(linea)
        if buf:
            contig = "".join(buf)
            kmeros_cepa.update(extraer_kmeros(contig, k))
            kmeros_cepa.update(extraer_kmeros(reverse_complement(contig), k))

    vector = np.zeros(len(indice_genes), dtype=np.float32)
    for idx, km_ref in enumerate(indice_genes):
        if not km_ref:
            continue
        coincidencias = len(km_ref.intersection(kmeros_cepa))
        if (coincidencias / len(km_ref)) >= umbral_cobertura:
            vector[idx] = 1.0

    return vector


def evaluar_piloto_espana():
    ckpt = torch.load("modelos/modelo_antibiograma_5ab.pth", map_location="cpu", weights_only=False)
    lista_genes = ckpt["lista_genes"]
    antibioticos = ckpt.get("antibioticos", ["CIP", "CTX", "CTZ", "CXM", "GEN"])

    clave_pesos = next(
        (k for k in ["estado_modelo", "model_state_dict", "state_dict", "pesos", "modelo"] if k in ckpt),
        None
    )
    if clave_pesos is None:
        clave_pesos = next(k for k, v in ckpt.items() if isinstance(v, dict))

    archivos_fna = sorted(glob.glob("Datos/genomas_espana/*.fna"))
    ids_cepas = [os.path.splitext(os.path.basename(r))[0] for r in archivos_fna]

    ruta_cache_X = "Datos/piloto_espana_X.npy"
    if os.path.exists(ruta_cache_X):
        print("Cargando matriz genómica ya mapeada desde Datos/piloto_espana_X.npy...")
        matriz_X = np.load(ruta_cache_X)
    else:
        indice_genes = construir_indice_referencia("Datos/referencia/referencia_10541_genes.fa", lista_genes, k=21)
        print(f"2. Mapeando {len(archivos_fna)} genomas españoles a la matriz de 10.541 genes...")
        matriz_X = []
        for ruta, gid in zip(archivos_fna, ids_cepas):
            vec = mapear_genoma_a_vector(ruta, indice_genes, k=21, umbral_cobertura=0.45)
            matriz_X.append(vec)
            print(f"   -> {gid}: {int(vec.sum())} genes accesorios detectados")
        matriz_X = np.array(matriz_X, dtype=np.float32)
        np.save(ruta_cache_X, matriz_X)

    X_tensor = torch.tensor(matriz_X, dtype=torch.float32)

    modelo = AntibiogramaVirtualAMR(num_genes=len(lista_genes), num_antibioticos=len(antibioticos))
    modelo.load_state_dict(ckpt[clave_pesos])
    modelo.eval()

    with torch.no_grad():
        logits = modelo(X_tensor)
        probs = torch.sigmoid(logits).numpy()

    df_esp = pd.read_csv("Datos/ecoli_espana_bvbrc.csv", dtype={"genome_id": str}).set_index("genome_id")

    print("\n" + "=" * 85)
    print("RESULTADOS ZERO-SHOT (MODELO UK -> CEPAS CLÍNICAS ESPAÑOLAS 2018-2022)")
    print("=" * 85)

    aciertos_totales = 0
    comparaciones_totales = 0
    vme_totales = 0
    resistentes_reales = 0

    for i, gid in enumerate(ids_cepas):
        fila_real = df_esp.loc[gid]
        anio = int(fila_real["collection_year"]) if pd.notna(fila_real["collection_year"]) else "?"
        detalles = []
        for j, ab in enumerate(antibioticos):
            real = fila_real.get(ab, np.nan)
            if pd.isna(real):
                continue
            p = probs[i, j]
            pred = "R" if p >= 0.5 else "S"
            ok = "✅" if pred == real else "❌"
            comparaciones_totales += 1
            if pred == real:
                aciertos_totales += 1
            if real == "R":
                resistentes_reales += 1
                if pred == "S":
                    vme_totales += 1
            detalles.append(f"{ab}: Real={real} | Pred={pred} ({p*100:.0f}%) {ok}")

        print(f"\nCepa {gid} (Año {anio}):")
        print("  " + "  ||  ".join(detalles))

    print("\n" + "=" * 85)
    print(f"Precisión global Zero-Shot en piloto español: {aciertos_totales}/{comparaciones_totales} ({aciertos_totales/comparaciones_totales*100:.1f} %)")
    print(f"Very Major Errors (Falsos Negativos clínicos): {vme_totales}/{resistentes_reales} resistentes reales")
    print("=" * 85)


if __name__ == "__main__":
    evaluar_piloto_espana()