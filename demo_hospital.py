"""
Demo de antibiograma virtual sobre la cohorte clínica española.

Usa el modelo ADAPTADO Y CALIBRADO (modelo_antibiograma_espana_calibrado.pth)
con sus umbrales clínicos, no el modelo UK con umbral 0.50: ese es justamente
el escenario que el propio trabajo demuestra inseguro (28–58% de VME).

Los aislados mostrados salen del test independiente, nunca de las cepas
usadas para ajustar el modelo o calibrar los umbrales.

USO:
    python demo_hospital.py                     # 3 casos representativos
    python demo_hospital.py --genome-id 562.X   # un aislado concreto
    python demo_hospital.py --n 5               # más casos
    python demo_hospital.py --modelo otro.pth   # otro checkpoint

AVISO: software de investigación. No apto para decisiones clínicas.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from amr_utils import (  # noqa: E402
    cargar_checkpoint,
    construir_etiquetas,
    construir_modelo,
    fijar_semilla,
    grupos_clonales,
    particion_agrupada,
)

RUTA_MODELO = "modelos/modelo_antibiograma_espana_calibrado.pth"
RUTA_X = "Datos/espana_540_X.npy"
RUTA_IDS = "Datos/espana_540_ids.csv"
RUTA_META = "Datos/ecoli_espana_bvbrc.csv"
SEMILLA = 42

NOMBRES_COMPLETOS = {
    "CIP": "Ciprofloxacina (fluoroquinolona)",
    "CTX": "Cefotaxima     (cefalosporina 3ªG)",
    "CTZ": "Ceftazidima    (cefalosporina 3ªG)",
    "CXM": "Cefuroxima     (cefalosporina 2ªG)",
    "GEN": "Gentamicina    (aminoglucósido)",
}


def comprobar_ficheros(ruta_modelo):
    faltan = [r for r in (ruta_modelo, RUTA_X, RUTA_IDS, RUTA_META) if not os.path.exists(r)]
    if not faltan:
        return
    print("No encuentro estos ficheros:\n  " + "\n  ".join(faltan))
    print("\nPasos previos:")
    print("  python Notebooks/03_descarga_espana_bvbrc.py        # metadatos + fenotipos")
    print("  python Notebooks/04_preparar_referencia_y_genomas.py # FASTA de referencia")
    print("  python Notebooks/06_descargar_y_mapear_espana_540.py # matriz genómica")
    print("  python Notebooks/08_calibracion_clinica_y_figuras.py # modelo calibrado")
    sys.exit(1)


def elegir_casos(Y, M, idx_test, n):
    """
    Selecciona aislados representativos del test: primero uno totalmente
    sensible, luego el perfil más multirresistente, luego perfiles mixtos.
    Evita índices fijos a mano, que se rompen al cambiar la cohorte.
    """
    evaluables = [i for i in idx_test if M[i].sum() >= 3]
    if not evaluables:
        evaluables = list(idx_test)

    def n_r(i):
        return int((Y[i][M[i] == 1] == 1).sum())

    ordenados = sorted(evaluables, key=n_r)
    elegidos, vistos = [], set()

    for cand in (ordenados[0], ordenados[-1]):
        if cand not in vistos:
            elegidos.append(cand)
            vistos.add(cand)

    mixtos = [i for i in ordenados if 0 < n_r(i) < int(M[i].sum())]
    for cand in mixtos:
        if len(elegidos) >= n:
            break
        if cand not in vistos:
            elegidos.append(cand)
            vistos.add(cand)

    for cand in ordenados:
        if len(elegidos) >= n:
            break
        if cand not in vistos:
            elegidos.append(cand)
            vistos.add(cand)

    return elegidos[:n]


def titulo_caso(Y, M, i):
    n_eval = int(M[i].sum())
    n_r = int((Y[i][M[i] == 1] == 1).sum())
    if n_r == 0:
        return "perfil sensible"
    if n_eval and n_r == n_eval:
        return "perfil multirresistente"
    return f"perfil mixto ({n_r}/{n_eval} resistencias confirmadas)"


def main():
    ap = argparse.ArgumentParser(description="Antibiograma virtual genómico (E. coli, cohorte España)")
    ap.add_argument("--modelo", default=RUTA_MODELO, help="checkpoint a usar")
    ap.add_argument("--genome-id", default=None, help="BV-BRC genome_id concreto")
    ap.add_argument("--n", type=int, default=3, help="número de casos a mostrar")
    args = ap.parse_args()

    comprobar_ficheros(args.modelo)
    fijar_semilla(SEMILLA)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pesos, lista_genes, antibioticos, umbrales = cargar_checkpoint(args.modelo, map_location=dispositivo)
    if umbrales is None:
        print(f"⚠️  {args.modelo} no trae umbrales calibrados; uso 0.50, que NO es clínicamente seguro.")
        print("    Ejecuta Notebooks/08_calibracion_clinica_y_figuras.py para generarlos.\n")
        umbrales = np.full(len(antibioticos), 0.50, dtype=np.float32)

    X = np.load(RUTA_X)
    ids = pd.read_csv(RUTA_IDS, dtype={"genome_id": str})["genome_id"].tolist()
    df_meta = pd.read_csv(RUTA_META, dtype={"genome_id": str}).set_index("genome_id").loc[ids]

    if X.shape[1] != len(lista_genes):
        print(f"La matriz tiene {X.shape[1]} genes y el modelo espera {len(lista_genes)}.")
        print("Vuelve a generar la matriz con Notebooks/06_descargar_y_mapear_espana_540.py.")
        sys.exit(1)

    Y, M = construir_etiquetas(df_meta, antibioticos)
    grupos = grupos_clonales(df_meta, columna="mlst")
    _, idx_test = particion_agrupada(len(ids), grupos, test_size=0.40, semilla=SEMILLA)

    if args.genome_id:
        if args.genome_id not in ids:
            print(f"'{args.genome_id}' no está en la cohorte.")
            sys.exit(1)
        casos = [ids.index(args.genome_id)]
        if casos[0] not in set(idx_test):
            print("⚠️  Ese aislado participó en el ajuste del modelo: las cifras serán optimistas.\n")
    else:
        casos = elegir_casos(Y, M, idx_test, args.n)

    modelo = construir_modelo(pesos, X.shape[1], len(antibioticos), dispositivo)
    modelo.eval()

    print("\n" + "=" * 82)
    print("   ANTIBIOGRAMA VIRTUAL GENÓMICO — ESCHERICHIA COLI (cohorte España)")
    print(f"   Modelo: {os.path.basename(args.modelo)}")
    print(f"   Umbrales clínicos: " + ", ".join(f"{a}={u:.2f}" for a, u in zip(antibioticos, umbrales)))
    print("=" * 82)

    aciertos = total = 0

    for i in casos:
        x = torch.tensor(X[i], dtype=torch.float32, device=dispositivo).unsqueeze(0)
        with torch.no_grad():
            probs = torch.sigmoid(modelo(x)).squeeze(0).cpu().numpy()

        st = df_meta["mlst"].values[i] if "mlst" in df_meta.columns else "N/D"
        print(f"\n📋 AISLADO {ids[i]} — {titulo_caso(Y, M, i)}")
        print(f"   ST: {st} | genes accesorios detectados: {int(X[i].sum())} | "
              f"{'TEST independiente' if i in set(idx_test) else 'usado en ajuste'}")
        print("-" * 82)
        print(f"   {'ANTIBIÓTICO':<36} | {'RIESGO':<8} | {'UMBRAL':<6} | {'VEREDICTO':<13} | LAB REAL")
        print("-" * 82)

        for j, ab in enumerate(antibioticos):
            predice_r = probs[j] >= umbrales[j]
            veredicto = "🔴 RESISTENTE" if predice_r else "🟢 SENSIBLE"

            if M[i, j] == 1:
                real_r = Y[i, j] == 1
                lab = "RESISTENTE" if real_r else "SENSIBLE"
                total += 1
                if predice_r == real_r:
                    aciertos += 1
                elif real_r and not predice_r:
                    lab += "  ⚠️ VME"
            else:
                lab = "N/D"

            print(f"   {NOMBRES_COMPLETOS.get(ab, ab):<36} | {probs[j]*100:6.1f} % | "
                  f"{umbrales[j]:6.2f} | {veredicto:<13} | {lab}")

    if total:
        print("\n" + "-" * 82)
        print(f"   Concordancia en los casos mostrados: {aciertos}/{total}")

    print("\n" + "=" * 82)
    print("   AVISO: herramienta de investigación, orientada a cribado rule-out.")
    print("   Opera con 24–55% de falsos positivos por diseño. No sustituye el")
    print("   antibiograma fenotípico ni debe guiar la prescripción.")
    print("=" * 82 + "\n")


if __name__ == "__main__":
    main()
