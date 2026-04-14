# ============================================================
# PASO 01 — La neurona individual
# Corre este archivo en VS Code con: python paso_01_neurona.py
# ============================================================

import numpy as np

print("=" * 50)
print("PASO 01: Anatomía de una neurona")
print("=" * 50)

# ── Entradas ─────────────────────────────────────────────
# Imagina que estás prediciendo el precio de una casa
# x1 = área (m²) normalizada
# x2 = número de habitaciones normalizado
# x3 = distancia al centro normalizada
x = np.array([1.2, 0.5, -0.8])
print(f"\n📥 Entradas x     : {x}")
print(f"   shape          : {x.shape}  ← (3 features)")

# ── Pesos ────────────────────────────────────────────────
# Estos los APRENDE la red durante el entrenamiento
# Por ahora los ponemos a mano para entender
w = np.array([0.1, 0.3, -0.2])
print(f"\n⚖️  Pesos w        : {w}")
print(f"   shape          : {w.shape}  ← mismo tamaño que x")

# ── Bias ─────────────────────────────────────────────────
# Desplaza la frontera de decisión
b = 0.5
print(f"\n➕ Bias b          : {b}")

# ── Suma ponderada (pre-activación) ──────────────────────
# z = w1*x1 + w2*x2 + w3*x3 + b
# np.dot hace exactamente eso, pero de forma vectorizada
z = np.dot(w, x) + b
print(f"\n🔢 Pre-activación z = w·x + b")
print(f"   Cálculo manual  : {w[0]}*{x[0]} + {w[1]}*{x[1]} + {w[2]}*{x[2]} + {b}")
print(f"   Resultado z     : {z:.4f}")

# ── Función de activación (ReLU) ─────────────────────────
# ReLU: si z > 0 pasa el valor, si z <= 0 devuelve 0
a = np.maximum(0, z)
print(f"\n⚡ Activación ReLU  a = max(0, z)")
print(f"   Resultado a     : {a:.4f}")

# ── Experimento: ¿qué pasa si cambiamos los pesos? ───────
print("\n" + "-" * 50)
print("🧪 EXPERIMENTO: cambiando los pesos")
print("-" * 50)

for escenario, w_test in [
    ("Pesos originales", np.array([0.1, 0.3, -0.2])),
    ("Más peso a feature 1", np.array([0.9, 0.1, -0.1])),
    ("Pesos negativos", np.array([-0.5, -0.3, -0.2])),
]:
    z_test = np.dot(w_test, x) + b
    a_test = np.maximum(0, z_test)
    print(f"  {escenario:25s} → z={z_test:+.3f}  a={a_test:.3f}")

print("\n✅ Ejecutado correctamente. Sigue con paso_02_activaciones.py")
