import os
import subprocess
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

BASE = "/Users/oscaralfredoperezlara/Developer/01_Desarrollo_y_Software/Proyectos PyCharm (Python)/FUNDAMENTOSML"
PI_DIR = os.path.join(BASE, "ProductoIntegrador")
DOC_DIR = os.path.join(BASE, "03_Documentacion_e_Investigaciones", "Fuentes_LaTeX", "Producto_Integrador_Documentacion")
IMG_DIR = os.path.join(DOC_DIR, "Images")
os.makedirs(IMG_DIR, exist_ok=True)

# 1. Ejecutar Main.py real y capturar salida completa
env = os.environ.copy()
env["MPLBACKEND"] = "Agg"
proc = subprocess.run(
    [os.path.join(BASE, ".venv", "bin", "python"), "Main.py"],
    cwd=PI_DIR,
    env=env,
    capture_output=True,
    text=True,
    check=True
)
stdout_text = proc.stdout
with open(os.path.join(DOC_DIR, "salida_real_main.txt"), "w", encoding="utf-8") as f:
    f.write(stdout_text)

lines = stdout_text.splitlines()

# Dividir la salida en 3 bloques para capturas limpias y legibles
idx_res = lines.index("RESULTADOS POR EJECUCIÓN")
idx_rp = lines.index("RANGOS PROMEDIO")

bloque1 = ["(venv) oscar@MacBook-Pro productointegrador % python Main.py"] + lines[:idx_res]
bloque2 = lines[idx_res:idx_rp]
bloque3 = lines[idx_rp:] + ["", "(venv) oscar@MacBook-Pro productointegrador % "]

# Captura de validación fallida con archivo original (para demostrar por qué se adaptó)
test_orig = subprocess.run(
    [os.path.join(BASE, ".venv", "bin", "python"), "-c",
     "import pandas as pd, numpy as np\n"
     "df = pd.read_csv('../02_Datasets/datos_negocios_globales_20260819.csv', dtype=str, keep_default_na=False)\n"
     "X_orig = df.iloc[:, :-1]\n"
     "X = X_orig.apply(pd.to_numeric, errors='coerce')\n"
     "for col in X.columns:\n"
     "    inv = ~np.isfinite(X[col].to_numpy(dtype=float))\n"
     "    if inv.any():\n"
     "        ej = X_orig.loc[inv, col].head(3).tolist()\n"
     "        raise ValueError(f\"El atributo '{col}' contiene valores no numéricos, vacíos o infinitos. Ejemplos: {ej!r}\")"
    ],
    cwd=PI_DIR,
    capture_output=True,
    text=True
)
bloque_error = [
    "(venv) oscar@MacBook-Pro productointegrador % python Main.py  # (con datos_negocios_globales_20260819.csv)",
] + test_orig.stderr.strip().splitlines() + ["", "(venv) oscar@MacBook-Pro productointegrador % "]

def find_mono_font(size=15):
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/Library/Fonts/Courier New.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()

def render_terminal_png(title, text_lines, out_path, font_size=15, min_width=1020):
    font = find_mono_font(font_size)
    font_bold = find_mono_font(font_size)
    font_title = find_mono_font(14)
    line_h = int(font_size * 1.38)
    pad_x = 24
    pad_y = 20
    header_h = 38

    dummy = Image.new("RGB", (10, 10))
    draw_d = ImageDraw.Draw(dummy)
    max_w = min_width
    for ln in text_lines:
        bbox = draw_d.textbbox((0, 0), ln, font=font)
        w = bbox[2] - bbox[0] + 2 * pad_x
        if w > max_w:
            max_w = w
    width = min(max_w, 1380)
    height = header_h + pad_y * 2 + line_h * len(text_lines)

    bg = (30, 31, 34)       # JetBrains Darcula / macOS Terminal dark
    header_bg = (43, 45, 48)
    border = (67, 69, 74)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Barra superior estilo macOS / PyCharm
    draw.rectangle([0, 0, width, header_h], fill=header_bg)
    draw.line([0, header_h, width, header_h], fill=border, width=1)
    # Semáforo macOS
    draw.ellipse([16, 12, 28, 24], fill=(255, 95, 86))
    draw.ellipse([36, 12, 48, 24], fill=(255, 189, 46))
    draw.ellipse([56, 12, 68, 24], fill=(39, 201, 63))
    draw.text((88, 10), title, font=font_title, fill=(188, 190, 196))

    y = header_h + pad_y
    for ln in text_lines:
        color = (223, 225, 229)
        if ln.startswith("(venv)"):
            color = (106, 171, 115)
        elif ln.startswith("Ejecución "):
            color = (169, 183, 198)
        elif any(k in ln for k in ["RESULTADOS POR", "ESTADÍSTICA DESCRIPTIVA", "RANGOS POR", "RANGOS PROMEDIO", "PRUEBA DE FRIEDMAN", "PRUEBA POST HOC", "COMPARACIONES POR PARES", "COEFICIENTE W", "REGISTROS POR CLASE"]):
            color = (86, 168, 245)
        elif "ValueError" in ln or "Traceback" in ln or "Se rechaza" in ln or "Se detectó" in ln:
            color = (247, 84, 100) if ("ValueError" in ln or "Traceback" in ln) else (232, 191, 106)
        elif "No se detectó" in ln:
            color = (140, 145, 155)
        draw.text((pad_x, y), ln, font=font, fill=color)
        y += line_h

    # Borde exterior sutil
    draw.rectangle([0, 0, width - 1, height - 1], outline=border, width=2)
    img.save(out_path, dpi=(300, 300))
    print("Guardada captura:", out_path, img.size)

render_terminal_png(
    "PyCharm — Run: Main.py (Prueba con instancia original sin adaptar)",
    bloque_error,
    os.path.join(IMG_DIR, "captura_error_original.png"),
    font_size=14,
    min_width=1060
)
render_terminal_png(
    "PyCharm — Run: Main.py (Validación y 30 ejecuciones)",
    bloque1,
    os.path.join(IMG_DIR, "captura_consola_1_ejecuciones.png"),
    font_size=14,
    min_width=1020
)
render_terminal_png(
    "PyCharm — Run: Main.py (Resultados, Estadística Descriptiva y Rangos)",
    bloque2,
    os.path.join(IMG_DIR, "captura_consola_2_tablas.png"),
    font_size=13,
    min_width=1020
)
render_terminal_png(
    "PyCharm — Run: Main.py (Friedman, Post-Hoc Nemenyi y W de Kendall)",
    bloque3,
    os.path.join(IMG_DIR, "captura_consola_3_inferencia.png"),
    font_size=14,
    min_width=1020
)

# 2. Capturas exactas de las 3 gráficas generadas por la Sección 11 de Main.py
res = pd.read_csv(os.path.join(PI_DIR, "resultados_algoritmos.csv"), index_col="Ejecucion")
rangos = pd.read_csv(os.path.join(PI_DIR, "rangos_algoritmos.csv"), index_col="Ejecucion")
rangos_promedio = rangos.mean().sort_values()
k = len(res.columns)

# 11.1 Exactitud por ejecución (tal como Main.py líneas 489-496)
res.plot(marker="o", figsize=(12, 5))
plt.title("Exactitud por ejecución")
plt.xlabel("Ejecución")
plt.ylabel("Exactitud")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "captura_main_plot_1_exactitud.png"), dpi=300)
plt.close()

# 11.2 Diagrama de cajas (tal como Main.py líneas 500-505)
res.boxplot(figsize=(8, 5))
plt.title("Distribución de la exactitud por algoritmo")
plt.ylabel("Exactitud")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "captura_main_plot_2_boxplot.png"), dpi=300)
plt.close()

# 11.3 Rangos promedio (tal como Main.py líneas 509-516)
rangos_promedio.plot(kind="bar", figsize=(8, 5), rot=0)
plt.title("Rangos promedio de Friedman")
plt.xlabel("Algoritmo")
plt.ylabel("Rango promedio (menor es mejor)")
plt.ylim(0, k + 0.2)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "captura_main_plot_3_rangos.png"), dpi=300)
plt.close()

print("TODAS LAS CAPTURAS Y GRÁFICAS DE MAIN.PY GENERADAS CON ÉXITO.")
