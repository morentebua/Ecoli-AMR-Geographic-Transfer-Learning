import urllib.request
import json
import pandas as pd


def consultar_api(url):
    headers = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def descargar_amr_espana():
    print("1. Buscando genomas de Escherichia coli aislados en España (BV-BRC)...")

    # Consultamos directamente los genomas de E. coli (taxon_id=562) con origen en España
    url_geo = (
        "https://www.bv-brc.org/api/genome/"
        "?and(eq(taxon_id,562),eq(isolation_country,Spain))"
        "&select(genome_id,genome_name,isolation_country,geographic_location,collection_year,host_name,isolation_source,mlst,assembly_accession)"
        "&limit(25000)"
    )

    genomas_espana = consultar_api(url_geo)
    df_geo = pd.DataFrame(genomas_espana)

    if df_geo.empty:
        print("No se encontraron registros con 'Spain' exacto.")
        return

    print(f"   -> Encontrados {len(df_geo)} genomas de E. coli en España.")

    # 2. Descargar los fenotipos AMR solo para esos genomas españoles
    print("2. Descargando antibiogramas reales asociados a esas cepas...")
    ids_espana = df_geo["genome_id"].unique().tolist()
    registros_amr = []
    bloque = 200

    for i in range(0, len(ids_espana), bloque):
        lote = ",".join(ids_espana[i:i + bloque])
        url_amr = (
            f"https://www.bv-brc.org/api/genome_amr/"
            f"?and(in(genome_id,({lote})),in(antibiotic,(ciprofloxacin,cefotaxime,ceftazidime,cefuroxime,gentamicin)),"
            f"in(resistant_phenotype,(Resistant,Susceptible)))"
            f"&select(genome_id,antibiotic,resistant_phenotype,measurement_sign,measurement_value,measurement_unit,laboratory_typing_method)"
            f"&limit(5000)"
        )
        registros_amr.extend(consultar_api(url_amr))

    if not registros_amr:
        print("⚠️ Ninguno de los genomas españoles tenía fenotipos cargados para esos 5 antibióticos.")
        return

    df_amr = pd.DataFrame(registros_amr)
    print(f"   -> Descargadas {len(df_amr)} pruebas de sensibilidad antibiótica.")

    # 3. Cruzar y formatear en tabla limpia
    mapa_ab = {
        "ciprofloxacin": "CIP",
        "cefotaxime": "CTX",
        "ceftazidime": "CTZ",
        "cefuroxime": "CXM",
        "gentamicin": "GEN"
    }
    mapa_feno = {"Resistant": "R", "Susceptible": "S"}

    df_amr["AB_CODE"] = df_amr["antibiotic"].map(mapa_ab)
    df_amr["FENOTIPO"] = df_amr["resistant_phenotype"].map(mapa_feno)

    df_pivote = (
        df_amr.drop_duplicates(subset=["genome_id", "AB_CODE"])
        .pivot(index="genome_id", columns="AB_CODE", values="FENOTIPO")
        .reset_index()
    )

    df_final = pd.merge(df_geo.drop_duplicates("genome_id"), df_pivote, on="genome_id", how="inner")

    ruta_salida = "Datos/ecoli_espana_bvbrc.csv"
    df_final.to_csv(ruta_salida, index=False)

    print("\n" + "=" * 70)
    print(f"✅ GUARDADO EN: {ruta_salida} ({len(df_final)} cepas españolas con fenotipo)")
    print("=" * 70)
    print("\nDistribución por año de recogida en España:")
    print(df_final["collection_year"].value_counts(dropna=False).sort_index())
    print("\nConteo de fenotipos disponibles por antibiótico:")
    for col in ["CIP", "CTX", "CTZ", "CXM", "GEN"]:
        if col in df_final.columns:
            print(f"  {col}: {df_final[col].value_counts().to_dict()}")


if __name__ == "__main__":
    descargar_amr_espana()