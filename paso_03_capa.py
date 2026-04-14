# ============================================================
# PASO 03 — Capa densa con Batch Processing
# Corre este archivo en VS Code con: python paso_03_capa.py
# ============================================================

import numpy as np

print("=" * 50)
print("PASO 03: Capa densa + Batch Processing")
print("=" * 50)

# ── Funciones de activación (copiadas del paso 02) ───────
def relu(x):  return np.maximum(0, x)
def sigmoid(x): return 1 / (1 + np.exp(-x))
def gelu(x):
    c = np.sqrt(2 / np.pi) * (x + 0.044715 * np.power(x, 3))
    return 0.5 * x * (1 + np.tanh(c))

ACTIVACIONES = {"relu": relu, "sigmoid": sigmoid, "gelu": gelu}

# ── Clase DenseLayer ──────────────────────────────────────
class DenseLayer:
    """
    Capa densa (fully connected).

    Parámetros:
        input_dim  : número de features de entrada
        output_dim : número de neuronas en esta capa
        activation : 'relu', 'sigmoid' o 'gelu'
    """

    def __init__(self, input_dim, output_dim, activation="relu"):
        # Inicialización He — recomendada para ReLU
        # Divide por sqrt(input_dim) para evitar explotar/desvanecerse
        self.W = np.random.randn(output_dim, input_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros((1, output_dim))
        self.activation_fn = ACTIVACIONES[activation]
        self.activation_name = activation

        print(f"  Capa creada: {input_dim} → {output_dim}  |  activación: {activation}")
        print(f"    W shape: {self.W.shape}  b shape: {self.b.shape}")

    def forward(self, X):
        """
        Forward pass.
        X shape: [batch_size, input_dim]
        retorna: [batch_size, output_dim]
        """
        # Auditoría de dimensiones (quita el assert en producción)
        assert X.shape[1] == self.W.shape[1], (
            f"❌ Error de dimensiones: X tiene {X.shape[1]} features "
            f"pero W espera {self.W.shape[1]}"
        )

        z = np.dot(X, self.W.T) + self.b  # (batch, output_dim)
        a = self.activation_fn(z)
        return a


# ── DEMO 1: una sola capa ─────────────────────────────────
print("\n📦 DEMO 1: capa individual")
print("-" * 40)

np.random.seed(42)

capa = DenseLayer(input_dim=3, output_dim=5, activation="relu")

# Batch de 4 muestras, 3 features cada una
X_batch = np.array([
    [1.2,  0.5, -0.8],   # muestra 1
    [0.3, -1.2,  0.7],   # muestra 2
    [-0.5, 2.1,  0.1],   # muestra 3
    [0.8,  0.9, -1.5],   # muestra 4
])

print(f"\n  Entrada X shape : {X_batch.shape}  ← (4 muestras, 3 features)")

salida = capa.forward(X_batch)
print(f"  Salida  a shape : {salida.shape}  ← (4 muestras, 5 neuronas)")
print(f"\n  Primeras 2 filas de salida:")
print(f"  {salida[:2].round(4)}")

# ── DEMO 2: encadenar dos capas ───────────────────────────
print("\n📦 DEMO 2: dos capas encadenadas")
print("-" * 40)

np.random.seed(42)

capa1 = DenseLayer(input_dim=10, output_dim=64, activation="relu")
capa2 = DenseLayer(input_dim=64, output_dim=32, activation="gelu")
capa3 = DenseLayer(input_dim=32, output_dim=1,  activation="sigmoid")

# Batch de 8 muestras con 10 features
X = np.random.randn(8, 10)
print(f"\n  Entrada     : {X.shape}")

a1 = capa1.forward(X)
print(f"  Tras capa 1 : {a1.shape}")

a2 = capa2.forward(a1)
print(f"  Tras capa 2 : {a2.shape}")

a3 = capa3.forward(a2)
print(f"  Salida final: {a3.shape}  ← probabilidades entre 0 y 1")
print(f"\n  Probabilidades predichas (primeras 4):")
print(f"  {a3[:4].flatten().round(4)}")

# ── DEMO 3: qué pasa con dimensiones incorrectas ─────────
print("\n📦 DEMO 3: error de dimensiones (educativo)")
print("-" * 40)
try:
    X_malo = np.random.randn(4, 99)   # 99 features cuando se esperan 10
    capa1.forward(X_malo)
except AssertionError as e:
    print(f"\n  {e}")
    print("  ✅ El assert detectó el error antes de que NumPy explote")

print("\n✅ Ejecutado correctamente. Sigue con paso_04_red_completa.py")
