import os
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch


def reverse_complement(seq):
    tabla = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    return seq.translate(tabla)[::-1]


def extraer_kmeros(seq, k=17):
    seq = seq.upper()
    return {seq[i:i + k] for i in range(len(seq) - k + 1) if "N" not in seq[i:i + k]}


def construir_indice_referencia(ruta_fasta, lista_genes, k=17):
    print(f"1. Indexando k-meros (k={k}) de los genes de referencia...")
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


def descargar_un_genoma(gid):
    ruta_fna = f"Datos/genomas_espana/{gid}.fna"
    if os.path.exists(ruta_fna) and os.path.getsize(ruta_fna) > 1000:
        return gid, True, "cache"

    url_seq = (
        f"https://www.bv-brc.org/api/genome_sequence/"
        f"?eq(genome_id,{gid})&select(accession,description,sequence)&limit(5000)"
    )
    headers = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }

    for intento in range(3):
        try:
            req = urllib.request.Request(url_seq, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                contigs = json.loads(resp.read().decode("utf-8"))

            if not contigs:
                return gid, False, "sin_contigs"

            with open(ruta_fna, "w", encoding="utf-8") as f:
                for c in contigs:
                    seq = c.get("sequence", "")
                    if seq:
                        f.write(f">{c.get('accession', 'contig')}\n{seq}\n")
            return gid, True, "descargado"
        except Exception as e:
            time.sleep(1.5 * (intento + 1))

    return gid, False, "error_red"


def mapear_genoma_a_vector(ruta_fna, indice_genes, k=17, umbral_cobertura=0.35):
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


def procesar_cohorte_espana():
    os.makedirs("Datos/genomas_espana", exist_ok=True)

    df_esp = pd.read_csv("Datos/ecoli_espana_bvbrc.csv", dtype={"genome_id": str})
    ids_todos = df_esp["genome_id"].tolist()
    print(f"Total de cepas españolas a procesar: {len(ids_todos)}")

    # Fase A: Descarga paralela (8 hilos) desde BV-BRC
    print("\n--- FASE A: Descargando genomas FASTA en paralelo ---")
    ok_ids = []
    fallos = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futuros = {executor.submit(descargar_un_genoma, gid): gid for gid in ids_todos}
        for idx, fut in enumerate(as_completed(futuros), 1):
            gid, exito, estado = fut.result()
            if exito:
                ok_ids.append(gid)
            else:
                fallos += 1
            if idx % 50 == 0 or idx == len(ids_todos):
                print(f"  Progreso descarga: {idx}/{len(ids_todos)} (OK: {len(ok_ids)}, Fallos: {fallos})")

    # Mantener el orden original del CSV para los que se descargaron bien
    ok_set = set(ok_ids)
    ids_validos = [gid for gid in ids_todos if gid in ok_set]
    print(f"\n✅ Genomas listos en disco: {len(ids_validos)}/{len(ids_todos)}")

    # Fase B: Mapeo genómico a los 10.541 genes (k=17, umbral=0.35 para capturar variantes alélicas)
    print("\n--- FASE B: Mapeando genomas españoles a matriz de 10.541 genes ---")
    ckpt = torch.load("modelos/modelo_antibiograma_5ab.pth", map_location="cpu", weights_only=False)
    lista_genes = ckpt["lista_genes"]

    indice_genes = construir_indice_referencia("Datos/referencia/referencia_10541_genes.fa", lista_genes, k=17)

    matriz_X = np.zeros((len(ids_validos), len(lista_genes)), dtype=np.float32)
    t0 = time.time()

    for i, gid in enumerate(ids_validos):
        ruta_fna = f"Datos/genomas_espana/{gid}.fna"
        matriz_X[i] = mapear_genoma_a_vector(ruta_fna, indice_genes, k=17, umbral_cobertura=0.35)

        if (i + 1) % 25 == 0 or (i + 1) == len(ids_validos):
            transcurrido = time.time() - t0
            media_genes = matriz_X[:i + 1].sum(axis=1).mean()
            print(
                f"  Mapeadas {i + 1}/{len(ids_validos)} cepas | "
                f"Media genes detectados: {media_genes:.0f} | Tiempo: {transcurrido:.1f}s"
            )

    np.save("Datos/espana_540_X.npy", matriz_X)
    pd.Series(ids_validos, name="genome_id").to_csv("Datos/espana_540_ids.csv", index=False)

    print("\n" + "=" * 75)
    print(f"✅ MATRIZ COMPLETA GUARDADA: Datos/espana_540_X.npy {matriz_X.shape}")
    print("=" * 75)


if __name__ == "__main__":
    procesar_cohorte_espana()