import os
import zipfile
import gzip
import torch


def preparar_referencia_10541():
    ruta_zip = "Datos/referencia/pan_genome_sequences.zip"
    ruta_fasta_final = "Datos/referencia/referencia_10541_genes.fa"

    if not os.path.exists(ruta_zip):
        print(f"⚠️ No encuentro {ruta_zip}.")
        return

    # 1. Cargar los 10.541 genes exactos de tu modelo
    ckpt = torch.load("modelos/modelo_antibiograma_5ab.pth", map_location="cpu", weights_only=False)
    lista_genes = ckpt["lista_genes"]
    genes_modelo = set(lista_genes)
    print(f"1. Genes esperados por tu modelo: {len(genes_modelo)}")

    # 2. Extraer cada gen emparejando correctamente los .fa.gz
    print("2. Extrayendo tus 10.541 secuencias de referencia desde pan_genome_sequences.zip...")
    secuencias_encontradas = {}

    with zipfile.ZipFile(ruta_zip, "r") as zf:
        for miembro in zf.namelist():
            if not miembro.endswith(".fa.gz"):
                continue

            base = os.path.basename(miembro)
            # Quitamos exactamente '.fa.gz' (los últimos 6 caracteres)
            nombre_gen = base[:-6]

            if nombre_gen in genes_modelo and nombre_gen not in secuencias_encontradas:
                datos_comprimidos = zf.read(miembro)
                texto_fasta = gzip.decompress(datos_comprimidos).decode("utf-8", errors="ignore")

                # Cogemos la primera secuencia representativa del alineamiento
                seq_actual = []
                leyendo_primera = False
                for linea in texto_fasta.splitlines():
                    linea = linea.strip()
                    if linea.startswith(">"):
                        if leyendo_primera:
                            break
                        leyendo_primera = True
                    elif leyendo_primera and linea:
                        seq_actual.append(linea.replace("-", ""))

                if seq_actual:
                    secuencias_encontradas[nombre_gen] = "".join(seq_actual)

    # 3. Guardar el FASTA limpio y compacto en el orden exacto de tu red neuronal
    with open(ruta_fasta_final, "w", encoding="utf-8") as out:
        for gen in lista_genes:
            if gen in secuencias_encontradas:
                out.write(f">{gen}\n{secuencias_encontradas[gen]}\n")

    tam_mb = os.path.getsize(ruta_fasta_final) / (1024 * 1024)
    print(f"\n✅ Referencia compacta creada: {ruta_fasta_final} ({tam_mb:.2f} MB)")
    print(f"🎯 Genes emparejados con éxito: {len(secuencias_encontradas)} / {len(genes_modelo)}")


if __name__ == "__main__":
    preparar_referencia_10541()