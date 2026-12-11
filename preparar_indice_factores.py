from pathlib import Path
from time import perf_counter

from indice_clima import preparar_indice_nombre

BASE = Path(__file__).resolve().parent

fichero = (
    BASE
    / "datos"
    / "TF-Surfer_mm1_1951_2025_TablaBase_mm20.csv"
)


def mostrar_progreso(leidos, total, mensaje):
    porcentaje = 100 * leidos / max(total, 1)
    print(
        f"\r{porcentaje:6.2f}% — {mensaje:<65}",
        end="",
        flush=True,
    )


inicio = perf_counter()

indice = preparar_indice_nombre(
    str(fichero),
    progreso=mostrar_progreso,
)

print(f"\nÍndice terminado: {indice}")
print(f"Tiempo: {perf_counter() - inicio:.1f} segundos")