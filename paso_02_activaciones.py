# ============================================================
# PASO 02 — Funciones de activación
# Corre este archivo en VS Code con: python paso_02_activaciones.py
# ============================================================

import numpy as np

print("=" * 50)
print("PASO 02: Funciones de activación")
print("=" * 50)

# ── Definición de cada activación ────────────────────────

def sigmoid(x):
    """
    Rango de salida: (0, 1)
    Uso: clasificación binaria en la capa de salida
    Problema: Vanishing Gradient en redes profundas
    """
    return 1 / (1 + np.exp(-x))

def relu(x):
    """
    Fórmula: max(0, x)
    Uso: capas ocultas — la más usada en la práctica
    Ventaja: gradiente fluye bien, computacionalmente barata
    """
    return np.maximum(0, x)

def tanh(x):
    """
    Rango de salida: (-1, 1)
    Uso: RNNs, señales centradas en 0
    """
    return np.tanh(x)

def gelu(x):
    """
    Gaussian Error Linear Unit
    Uso: Transformers modernos (GPT, BERT)
    Ventaja: diferenciable en todo su dominio, efecto regularizador
    """
    c = np.sqrt(2 / np.pi) * (x + 0.044715 * np.power(x, 3))
    return 0.5 * x * (1 + np.tanh(c))

# ── Probar con un rango de valores ───────────────────────
print("\n📊 Comparando salidas para distintos valores de z:")
print(f"\n{'z':>6} | {'Sigmoid':>8} | {'ReLU':>8} | {'Tanh':>8} | {'GELU':>8}")
print("-" * 50)

valores_z = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]
for z in valores_z:
    print(f"{z:>6.1f} | {sigmoid(z):>8.4f} | {relu(z):>8.4f} | {tanh(z):>8.4f} | {gelu(z):>8.4f}")

# ── Por qué importa la no-linealidad ─────────────────────
print("\n" + "-" * 50)
print("🧠 ¿Por qué necesitamos activaciones no-lineales?")
print("-" * 50)

x = np.array([1.0, 2.0])
W1 = np.array([[0.5, -0.3], [0.2,  0.8]])
W2 = np.array([[0.1,  0.4], [-0.2, 0.6]])

# Sin activación: dos capas lineales = una sola capa lineal
z1_sin = np.dot(W1, x)
z2_sin = np.dot(W2, z1_sin)
W_equiv = np.dot(W2, W1)
z_directo = np.dot(W_equiv, x)

print(f"\n  Capa 1 → Capa 2 sin activación : {z2_sin}")
print(f"  W2 @ W1 directo (equivalente)  : {z_directo}")
print(f"  ¿Son iguales? {np.allclose(z2_sin, z_directo)}")
print(f"\n  ⚠️  Sin activación, 2 capas = 1 capa. La profundidad no sirve de nada.")

# Con activación: los resultados divergen
z1_con = relu(np.dot(W1, x))
z2_con = np.dot(W2, z1_con)
print(f"\n  Capa 1 → ReLU → Capa 2         : {z2_con}")
print(f"  W2 @ W1 directo                : {z_directo}")
print(f"  ¿Son iguales? {np.allclose(z2_con, z_directo)}")
print(f"\n  ✅ Con ReLU, la red puede aprender relaciones no-lineales.")

# ── Cuándo usar cuál ──────────────────────────────────────
print("\n" + "-" * 50)
print("📋 Guía rápida de selección")
print("-" * 50)
guia = [
    ("ReLU",    "Capas ocultas, redes densas y CNNs"),
    ("GELU",    "Transformers, modelos de lenguaje"),
    ("Sigmoid", "Salida de clasificación binaria"),
    ("Tanh",    "RNNs, cuando necesitas rango (-1, 1)"),
]
for fn, uso in guia:
    print(f"  {fn:<10} → {uso}")

print("\n✅ Ejecutado correctamente. Sigue con paso_03_capa.py")
