"""Crea la versión con soluciones de un notebook del Módulo 3.
Uso: python run.py <nombre_notebook.ipynb> <archivo_soluciones.py>
El archivo de soluciones define CELLS = [("md"|"code", texto), ...]."""
import sys, os, runpy, textwrap, nbformat
from nbclient import NotebookClient

BASE = "/mnt/user-data/outputs/Databank_Academy/Modulo_03_Regresion_Logistica_y_Scorecards/notebooks"
nombre, sol = sys.argv[1], sys.argv[2]
nb = nbformat.read(os.path.join(BASE, nombre), 4)
CELLS = runpy.run_path(sol)["CELLS"]

# 1) Ruta de datos: la carpeta de soluciones está un nivel más abajo
n = 0
for c in nb.cells:
    if c.cell_type == "code" and 'DATA = Path("../datos")' in c.source:
        c.source = c.source.replace('DATA = Path("../datos")', 'DATA = Path("../../datos")'); n += 1
assert n == 1, n
# 2) Aviso de versión docente después del encabezado
aviso = ("> **VERSIÓN DOCENTE CON SOLUCIONES.** No distribuir a los alumnos. "
         "Las soluciones de los ejercicios están al final del notebook, en la sección **Soluciones**.")
nb.cells.insert(1, nbformat.v4.new_markdown_cell(aviso))
# 3) Soluciones al final
for kind, src in CELLS:
    src = textwrap.dedent(src).strip("\n")
    nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src))

out_dir = os.path.join(BASE, "notebooks_solucion"); os.makedirs(out_dir, exist_ok=True)
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": out_dir}}).execute()
nbformat.write(nb, os.path.join(out_dir, nombre))
# Resumen de las salidas de las soluciones
inicio = len(nb.cells) - len(CELLS)
for i, c in enumerate(nb.cells[inicio:], inicio):
    if c.cell_type != "code": continue
    for o in c.outputs:
        if o.output_type == "stream": print(f"[{i}]", o.text[:2500])
        elif o.output_type == "error": print(f"[{i}] ERROR", o.ename, o.evalue)
        elif "text/html" in o.get("data", {}):
            import re
            t = re.sub(r"<style.*?</style>", "", o.data["text/html"], flags=re.S); t = re.sub(r"<[^>]+>", " ", t); print(f"[{i}] HTML", re.sub(r"\s+", " ", t)[:2500])
        elif "image/png" in o.get("data", {}): print(f"[{i}] IMG")
print("OK", nombre)
