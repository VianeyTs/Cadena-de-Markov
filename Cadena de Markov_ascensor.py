"""
Cadenas de Markov - Equipo E

"""

import csv
import math
import os

# Construcción de la Matriz P

def cargar_dataset(ruta_csv):
    """Carga el dataset y devuelve lista de (origen, destino)."""
    transiciones = []
    with open(ruta_csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for fila in reader:
            transiciones.append((fila['piso_origen'].strip(),
                                  fila['piso_destino'].strip()))
    return transiciones


def construir_matriz_transicion(transiciones):
    """
    Pasos 1-5 del método de la profe:
    1. Identificar estados únicos
    2. Contar transiciones
    3. Matriz de conteos C
    4. Calcular probabilidades
    5. Construir matriz P (normalizada)
    """
    # Paso 1: estados únicos en orden lógico del edificio
    orden_natural = ['S1', 'L', '1', '2', '3']
    estados_presentes = set(o for o, _ in transiciones) | set(d for _, d in transiciones)
    estados = [e for e in orden_natural if e in estados_presentes]
    n = len(estados)
    idx = {e: i for i, e in enumerate(estados)}

    # Paso 2 & 3: Matriz de conteos C
    C = [[0] * n for _ in range(n)]
    for origen, destino in transiciones:
        if origen in idx and destino in idx:
            C[idx[origen]][idx[destino]] += 1

    # Paso 4 & 5: Dividir cada fila por su total → P (normalizada)
    P = [[0.0] * n for _ in range(n)]
    for i in range(n):
        total_fila = sum(C[i])
        if total_fila > 0:
            for j in range(n):
                P[i][j] = C[i][j] / total_fila

    return estados, C, P


# ─────────────────────────────────────────────────────────
#  ÁLGEBRA MATRICIAL DESDE CERO (sin numpy)
# ─────────────────────────────────────────────────────────

def multiplicar_matrices(A, B):
    """Multiplica dos matrices cuadradas."""
    n = len(A)
    R = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                R[i][j] += A[i][k] * B[k][j]
    return R


def potencia_matriz(P, n_pasos):
    """Calcula P^n_pasos por multiplicación iterativa."""
    n = len(P)
    # Empezar con la identidad
    resultado = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    base = [fila[:] for fila in P]
    exp = n_pasos
    # Exponenciación rápida por cuadrado (binary exponentiation)
    while exp > 0:
        if exp % 2 == 1:
            resultado = multiplicar_matrices(resultado, base)
        base = multiplicar_matrices(base, base)
        exp //= 2
    return resultado


def multiplicar_vector_matriz(v, M):
    """Multiplica vector fila v (lista) por matriz M → vector fila."""
    n = len(v)
    resultado = [0.0] * n
    for j in range(n):
        for k in range(n):
            resultado[j] += v[k] * M[k][j]
    return resultado


# ─────────────────────────────────────────────────────────
#  A. Probabilidad en el SIGUIENTE PASO
# ─────────────────────────────────────────────────────────

def siguiente_paso(P, estados, estado_inicial):
    """
    π₁ = π₀ · P
    Dado el piso actual, devuelve distribución de probabilidad para el próximo viaje.
    """
    n = len(estados)
    idx = {e: i for i, e in enumerate(estados)}
    if estado_inicial not in idx:
        return None, "Estado inicial no válido."

    pi0 = [0.0] * n
    pi0[idx[estado_inicial]] = 1.0
    pi1 = multiplicar_vector_matriz(pi0, P)
    return pi1, None


# ─────────────────────────────────────────────────────────
#  B. Probabilidad en N PASOS
# ─────────────────────────────────────────────────────────

def n_pasos(P, estados, estado_inicial, n, estado_objetivo=None):
    """
    πₙ = π₀ · P^n
    Si se especifica estado_objetivo devuelve su probabilidad particular.
    """
    idx = {e: i for i, e in enumerate(estados)}
    if estado_inicial not in idx:
        return None, None, "Estado inicial no válido."
    if estado_objetivo and estado_objetivo not in idx:
        return None, None, "Estado objetivo no válido."

    n_dim = len(estados)
    pi0 = [0.0] * n_dim
    pi0[idx[estado_inicial]] = 1.0
    Pn = potencia_matriz(P, n)
    pin = multiplicar_vector_matriz(pi0, Pn)

    prob_objetivo = None
    if estado_objetivo:
        prob_objetivo = pin[idx[estado_objetivo]]
    return pin, prob_objetivo, None


# ─────────────────────────────────────────────────────────
#  C. ESTADO MÁS PROBABLE A LARGO PLAZO (distribución estacionaria)
# ─────────────────────────────────────────────────────────

def estado_largo_plazo(P, estados, estado_inicial, n_grande=1000):
    """
    Método recomendado por la profe (Camino 1):
    Calcular P^n con n muy grande (≈ ∞).
    Se usa n=1000 para garantizar convergencia.
    Retorna la fila correspondiente al estado inicial de D = lim P^n.
    """
    idx = {e: i for i, e in enumerate(estados)}
    if estado_inicial not in idx:
        return None, "Estado inicial no válido."

    n_dim = len(estados)
    pi0 = [0.0] * n_dim
    pi0[idx[estado_inicial]] = 1.0
    Pn = potencia_matriz(P, n_grande)
    pi_inf = multiplicar_vector_matriz(pi0, Pn)

    # Normalizar por si hay error de redondeo acumulado
    total = sum(pi_inf)
    if total > 0:
        pi_inf = [x / total for x in pi_inf]

    estado_mas_probable = estados[pi_inf.index(max(pi_inf))]
    return pi_inf, estado_mas_probable


# ─────────────────────────────────────────────────────────
#  IMPRESIÓN ELEGANTE
# ─────────────────────────────────────────────────────────

def imprimir_matriz(titulo, M, etiquetas, espaciado=8):
    """Imprime una matriz con encabezados de fila y columna."""
    ancho = max(espaciado, max(len(e) for e in etiquetas) + 2)
    print(f"\n{'═'*60}")
    print(f"  {titulo}")
    print('═'*60)
    encabezado = " " * ancho + "".join(e.rjust(ancho) for e in etiquetas)
    print(encabezado)
    print("─" * len(encabezado))
    for i, fila in enumerate(M):
        if isinstance(fila[0], float):
            contenido = "".join(f"{v:.4f}".rjust(ancho) for v in fila)
        else:
            contenido = "".join(str(v).rjust(ancho) for v in fila)
        print(etiquetas[i].rjust(ancho) + contenido)
    print('═'*60)


def imprimir_distribucion(titulo, distribucion, estados):
    """Imprime un vector de probabilidades de forma legible."""
    print(f"\n{'─'*60}")
    print(f"  {titulo}")
    print('─'*60)
    for estado, prob in zip(estados, distribucion):
        barra = "█" * int(prob * 40)
        print(f"  {estado:>4}  {prob:.4f}  {barra}")
    idx_max = distribucion.index(max(distribucion))
    print(f"\n  ★ Estado más probable: {estados[idx_max]} ({distribucion[idx_max]*100:.2f}%)")
    print('─'*60)


# ─────────────────────────────────────────────────────────
#  GRAFO → IMAGEN PNG (para incluir en PDF)
# ─────────────────────────────────────────────────────────

def generar_grafo_imagen(P, estados, ruta_salida="grafo_ascensor.png"):
    """Dibuja el grafo de transiciones del ascensor usando matplotlib."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.patches import FancyArrowPatch
    except ImportError:
        print("  [!] matplotlib no disponible para grafo.")
        return False

    n = len(estados)
    # Posiciones en círculo
    angulos = [math.pi / 2 - 2 * math.pi * i / n for i in range(n)]
    pos = {e: (math.cos(a) * 1.6, math.sin(a) * 1.6) for e, a in zip(estados, angulos)}

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.axis('off')
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('#f8f9fa')

    UMBRAL = 0.03  # sólo dibujar aristas con prob > umbral

    # Colores
    COLOR_NODO = '#2c3e50'
    COLOR_NODO_BORDE = '#1abc9c'
    COLOR_FLECHA = '#7f8c8d'
    COLOR_FLECHA_ALTA = '#e74c3c'

    # Dibujar aristas
    idx = {e: i for i, e in enumerate(estados)}
    for i, origen in enumerate(estados):
        for j, destino in enumerate(estados):
            prob = P[i][j]
            if prob <= UMBRAL:
                continue
            xo, yo = pos[origen]
            xd, yd = pos[destino]

            color = COLOR_FLECHA_ALTA if prob >= 0.25 else COLOR_FLECHA
            lw = 1 + prob * 4

            if i == j:  # autolazo
                theta = angulos[i] + math.pi / 2
                cx = xo + 0.55 * math.cos(theta)
                cy = yo + 0.55 * math.sin(theta)
                loop = plt.Circle((cx, cy), 0.22, color=color,
                                   fill=False, linewidth=lw)
                ax.add_patch(loop)
                ax.annotate(f"{prob:.2f}",
                            xy=(cx + 0.26 * math.cos(theta),
                                cy + 0.26 * math.sin(theta)),
                            fontsize=7, color=color,
                            ha='center', va='center',
                            fontweight='bold')
            else:
                # Curva ligera para distinguir ida/vuelta
                dx, dy = xd - xo, yd - yo
                perp = (-dy, dx)
                norm = math.hypot(*perp)
                curva = 0.18 if P[j][i] > UMBRAL else 0.0
                mx = (xo + xd) / 2 + curva * perp[0] / norm
                my = (yo + yd) / 2 + curva * perp[1] / norm

                ax.annotate("",
                            xy=(xd, yd), xytext=(xo, yo),
                            arrowprops=dict(
                                arrowstyle="-|>",
                                color=color,
                                lw=lw,
                                connectionstyle=f"arc3,rad={0.2 if P[j][i]>UMBRAL else 0.05}"
                            ))
                # Etiqueta de probabilidad en el punto medio
                tx = (xo + xd) / 2 + (0.22 if P[j][i] > UMBRAL else 0.12) * perp[0] / norm
                ty = (yo + yd) / 2 + (0.22 if P[j][i] > UMBRAL else 0.12) * perp[1] / norm
                ax.text(tx, ty, f"{prob:.2f}", fontsize=7.5, color=color,
                        ha='center', va='center',
                        fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                                  alpha=0.7, edgecolor='none'))

    # Dibujar nodos
    for estado in estados:
        x, y = pos[estado]
        circulo = plt.Circle((x, y), 0.30,
                              color=COLOR_NODO, zorder=5)
        borde = plt.Circle((x, y), 0.33,
                            color=COLOR_NODO_BORDE, zorder=4)
        ax.add_patch(borde)
        ax.add_patch(circulo)
        ax.text(x, y, estado, color='white', fontsize=13,
                ha='center', va='center', zorder=6, fontweight='bold')

    ax.set_title("Grafo de Transiciones — Ascensor 5 Pisos",
                 fontsize=14, fontweight='bold', pad=20, color='#2c3e50')

    # Leyenda
    parche_alta = mpatches.Patch(color=COLOR_FLECHA_ALTA, label='P ≥ 0.25 (alta)')
    parche_baja = mpatches.Patch(color=COLOR_FLECHA, label='P < 0.25 (baja)')
    ax.legend(handles=[parche_alta, parche_baja], loc='lower right', fontsize=9)

    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✔ Grafo guardado en: {ruta_salida}")
    return True



#  PDF CON GRAFO INCLUIDO

def generar_pdf(P, C, estados, ruta_png, ruta_pdf="resultado_markov.pdf"):
    """Genera el PDF con la matriz de transición y el grafo."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, Image, PageBreak)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
    except ImportError:
        print("  [!] reportlab no disponible.")
        return

    doc = SimpleDocTemplate(ruta_pdf, pagesize=letter,
                            leftMargin=0.75*inch, rightMargin=0.75*inch,
                            topMargin=0.75*inch, bottomMargin=0.75*inch)
    estilos = getSampleStyleSheet()

    AZUL = colors.HexColor('#2c3e50')
    VERDE = colors.HexColor('#1abc9c')
    GRIS_CLARO = colors.HexColor('#ecf0f1')

    titulo_style = ParagraphStyle('titulo', parent=estilos['Title'],
                                   fontSize=18, textColor=AZUL,
                                   spaceAfter=6, alignment=TA_CENTER)
    sub_style = ParagraphStyle('sub', parent=estilos['Heading2'],
                                fontSize=13, textColor=AZUL, spaceBefore=14)
    normal_style = ParagraphStyle('normal', parent=estilos['Normal'],
                                   fontSize=10, leading=14)

    historia = []

    historia.append(Paragraph("Cadena de Markov — Ascensor 5 Pisos", titulo_style))
    historia.append(Paragraph("Matriz de Transición P y Grafo de Estados", estilos['Heading3']))
    historia.append(Spacer(1, 14))

    historia.append(Paragraph("Descripción del Problema", sub_style))
    historia.append(Paragraph(
        "Se analizan 2000 transiciones del ascensor entre los pisos "
        "<b>S1, L, 1, 2 y 3</b>. A partir del dataset se construye la "
        "Matriz de Transición P siguiendo los 5 pasos del método de "
        "cadenas de Markov homogéneas.", normal_style))
    historia.append(Spacer(1, 10))

    # ── Matriz de Conteos C ──
    historia.append(Paragraph("Paso 3 — Matriz de Conteos C", sub_style))
    datos_C = [[""] + estados]
    for i, e in enumerate(estados):
        datos_C.append([e] + [str(C[i][j]) for j in range(len(estados))])
    tabla_C = Table(datos_C, hAlign='CENTER')
    tabla_C.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), AZUL),
        ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
        ('BACKGROUND', (0, 0), (0, -1), AZUL),
        ('TEXTCOLOR',  (0, 0), (0, -1), colors.white),
        ('FONTNAME',   (0, 0), (-1, -1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, -1), 10),
        ('ALIGN',      (0, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (1, 1), (-1, -1), [colors.white, GRIS_CLARO]),
        ('GRID',       (0, 0), (-1, -1), 0.5, colors.grey),
        ('LEFTPADDING',  (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING',   (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING',(0, 0), (-1, -1), 5),
    ]))
    historia.append(tabla_C)
    historia.append(Spacer(1, 14))

    # ── Matriz de Transición P ──
    historia.append(Paragraph("Paso 5 — Matriz de Transición P (normalizada)", sub_style))
    datos_P = [[""] + estados]
    for i, e in enumerate(estados):
        datos_P.append([e] + [f"{P[i][j]:.4f}" for j in range(len(estados))])
    tabla_P = Table(datos_P, hAlign='CENTER')
    tabla_P.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), VERDE),
        ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
        ('BACKGROUND', (0, 0), (0, -1), VERDE),
        ('TEXTCOLOR',  (0, 0), (0, -1), colors.white),
        ('FONTNAME',   (0, 0), (-1, -1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, -1), 10),
        ('ALIGN',      (0, 0), (-1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (1, 1), (-1, -1), [colors.white, GRIS_CLARO]),
        ('GRID',       (0, 0), (-1, -1), 0.5, colors.grey),
        ('LEFTPADDING',  (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING',   (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING',(0, 0), (-1, -1), 5),
    ]))
    historia.append(tabla_P)
    historia.append(Spacer(1, 10))

    historia.append(Paragraph(
        "Verificación: cada fila de P suma exactamente 1.0 (matriz estocástica).",
        normal_style))
    sumas = [sum(P[i]) for i in range(len(estados))]
    for e, s in zip(estados, sumas):
        historia.append(Paragraph(f"  • Fila {e}: {s:.6f}", normal_style))

    # ── Grafo ──
    historia.append(PageBreak())
    historia.append(Paragraph("Grafo de Transiciones", sub_style))
    historia.append(Paragraph(
        "Cada nodo representa un piso del edificio. Las flechas indican las "
        "transiciones posibles; el número sobre cada flecha es la probabilidad "
        "de ese viaje. Se omiten aristas con probabilidad ≤ 0.03 para mayor legibilidad.",
        normal_style))
    historia.append(Spacer(1, 10))

    if os.path.exists(ruta_png):
        img = Image(ruta_png, width=6.5*inch, height=5.2*inch)
        historia.append(img)

    doc.build(historia)
    print(f"  ✔ PDF guardado en: {ruta_pdf}")


# ─────────────────────────────────────────────────────────
#  MENÚ INTERACTIVO
# ─────────────────────────────────────────────────────────

def menu_interactivo(P, estados):
    """Menú principal """
    nombres = ', '.join(estados)

    while True:
        print("\n")
        print("╔══════════════════════════════════════════════════╗")
        print("║      ASCENSOR — CADENA DE MARKOV                ║")
        print("╠══════════════════════════════════════════════════╣")
        print("║  A. Probabilidad en el siguiente paso           ║")
        print("║  B. Probabilidad de un estado en N pasos        ║")
        print("║  C. Estado más probable a largo plazo           ║")
        print("║  S. Salir                                        ║")
        print("╚══════════════════════════════════════════════════╝")
        opcion = input("  Elige una opción: ").strip().upper()

        if opcion == 'A':
            print(f"\n  Pisos disponibles: {nombres}")
            ei = input("  Piso actual (estado inicial): ").strip().upper()
            dist, err = siguiente_paso(P, estados, ei)
            if err:
                print(f"  ✗ {err}")
            else:
                imprimir_distribucion(
                    f"Distribución en el siguiente viaje desde {ei}", dist, estados)

        elif opcion == 'B':
            print(f"\n  Pisos disponibles: {nombres}")
            ei = input("  Piso inicial: ").strip().upper()
            try:
                n = int(input("  Número de pasos N: ").strip())
            except ValueError:
                print("  ✗ N debe ser un número entero.")
                continue
            eo = input(f"  Piso objetivo (Enter para ver todos, o uno de {nombres}): ").strip().upper()
            eo = eo if eo in estados else None
            dist, prob_obj, err = n_pasos(P, estados, ei, n, eo)
            if err:
                print(f"  ✗ {err}")
            else:
                imprimir_distribucion(
                    f"Distribución en {n} pasos desde {ei}", dist, estados)
                if eo:
                    print(f"\n  → P({eo} en paso {n} | inicio {ei}) = {prob_obj:.6f}  ({prob_obj*100:.2f}%)")

        elif opcion == 'C':
            print(f"\n  Pisos disponibles: {nombres}")
            ei = input("  Piso inicial: ").strip().upper()
            dist, estado_mp = estado_largo_plazo(P, estados, ei)
            if isinstance(dist, str):
                print(f"  ✗ {dist}")
            else:
                imprimir_distribucion(
                    f"Distribución estacionaria (largo plazo) desde {ei}", dist, estados)
                print(f"\n  ★ A lo largo del tiempo el ascensor tenderá a estar en: {estado_mp}")

        elif opcion == 'S':
            print("\n  ¡Hasta luego!\n")
            break
        else:
            print("  ✗ Opción no válida.")


# ─────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────

def resolver_ruta_csv():
    """
    Busca el CSV automáticamente junto al script o pide la ruta al usuario.
    Funciona en Windows, Linux y Mac.
    """
    # 1. Buscar en el mismo directorio que el script
    directorio_script = os.path.dirname(os.path.abspath(__file__))
    candidatos = [
        os.path.join(directorio_script, "Dataset_Viajes_Ascensor.csv"),
        os.path.join(directorio_script, "Dataset Viajes Ascensor.csv"),
        # Rutas Windows: Downloads/IA y Descargas/IA (cualquier usuario)
        os.path.join(os.path.expanduser("~"), "Downloads", "IA", "Dataset Viajes Ascensor.csv"),
        os.path.join(os.path.expanduser("~"), "Downloads", "IA", "Dataset_Viajes_Ascensor.csv"),
        os.path.join(os.path.expanduser("~"), "Descargas", "IA", "Dataset Viajes Ascensor.csv"),
        os.path.join(os.path.expanduser("~"), "Descargas", "IA", "Dataset_Viajes_Ascensor.csv"),
        # Ruta del servidor Linux
        "/mnt/user-data/uploads/Dataset_Viajes_Ascensor.csv",
    ]
    for ruta in candidatos:
        if os.path.isfile(ruta):
            return ruta

    # 2. No se encontró: pedir al usuario
    print("\n  ╔══════════════════════════════════════════════════════╗")
    print("  ║  No se encontró 'Dataset_Viajes_Ascensor.csv'       ║")
    print("  ║  Colócalo en la misma carpeta que este script, o    ║")
    print("  ║  ingresa la ruta completa a continuación.           ║")
    print("  ╚══════════════════════════════════════════════════════╝")
    while True:
        ruta = input("\n  Ruta del CSV: ").strip().strip('"').strip("'")
        if os.path.isfile(ruta):
            return ruta
        print(f"  ✗ Archivo no encontrado: {ruta}  — intenta de nuevo.")


def main():
    RUTA_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafo_ascensor.png")
    RUTA_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultado_markov.pdf")

    print("\n" + "═"*60)
    print("  CADENAS DE MARKOV — ASCENSOR")
    print("═"*60)

    # Cargar datos
    print("\n[1/5] Cargando dataset...")
    RUTA_CSV = resolver_ruta_csv()
    transiciones = cargar_dataset(RUTA_CSV)
    print(f"       Total de transiciones: {len(transiciones)}")

    # Construir P
    print("[2/5] Construyendo Matriz de Transición P...")
    estados, C, P = construir_matriz_transicion(transiciones)
    print(f"       Estados encontrados: {estados}")

    # Imprimir matrices
    imprimir_matriz("MATRIZ DE CONTEOS C", C, estados, espaciado=9)
    imprimir_matriz("MATRIZ DE TRANSICIÓN P", P, estados, espaciado=9)

    # Generar grafo
    print("\n[3/5] Generando grafo de transiciones...")
    generar_grafo_imagen(P, estados, RUTA_PNG)

    # Generar PDF
    print("[4/5] Generando PDF con grafo...")
    generar_pdf(P, C, estados, RUTA_PNG, RUTA_PDF)

    # Menú interactivo
    print("\n[5/5] Iniciando menú interactivo...")
    menu_interactivo(P, estados)


if __name__ == "__main__":
    main()
