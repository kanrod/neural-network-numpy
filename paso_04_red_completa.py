# ============================================================
# PASO 04 — Red neuronal completa
# Corre este archivo en VS Code con: python paso_04_red_completa.py
# ============================================================

import numpy as np

print("=" * 50)
print("PASO 04: Red neuronal completa")
print("=" * 50)

# ── Activaciones ─────────────────────────────────────────
def relu(x):    return np.maximum(0, x)
def sigmoid(x): return 1 / (1 + np.exp(-x))
def gelu(x):
    c = np.sqrt(2 / np.pi) * (x + 0.044715 * np.power(x, 3))
    return 0.5 * x * (1 + np.tanh(c))

ACTIVACIONES = {"relu": relu, "sigmoid": sigmoid, "gelu": gelu}

# ── DenseLayer (igual que el paso 03) ────────────────────
class DenseLayer:
    def __init__(self, input_dim, output_dim, activation="relu"):
        self.W  = np.random.randn(output_dim, input_dim) * np.sqrt(2.0 / input_dim)
        self.b  = np.zeros((1, output_dim))
        self.fn = ACTIVACIONES[activation]
        self.name = activation

    def forward(self, X):
        return self.fn(np.dot(X, self.W.T) + self.b)


# ── Red neuronal ─────────────────────────────────────────
class NeuralNetwork:
    """
    Red neuronal de capas densas totalmente configurable.

    Uso:
        red = NeuralNetwork()
        red.add_layer(DenseLayer(10, 64, "relu"))
        red.add_layer(DenseLayer(64, 1,  "sigmoid"))
        pred = red.predict(X_batch)
    """

    def __init__(self, nombre="MiRed"):
        self.capas  = []
        self.nombre = nombre

    def add_layer(self, capa):
        self.capas.append(capa)
        return self  # permite encadenamiento: red.add_layer(...).add_layer(...)

    def predict(self, X):
        """Forward pass a través de todas las capas."""
        activacion = X
        for capa in self.capas:
            activacion = capa.forward(activacion)
        return activacion

    def summary(self):
        """Muestra la arquitectura de la red."""
        print(f"\n{'─'*45}")
        print(f"  Red: {self.nombre}")
        print(f"{'─'*45}")
        print(f"  {'Capa':<6} {'Entrada':>8} → {'Salida':>6}  {'Activación':<10}  Parámetros")
        print(f"{'─'*45}")
        total_params = 0
        for i, capa in enumerate(self.capas):
            in_d  = capa.W.shape[1]
            out_d = capa.W.shape[0]
            params = in_d * out_d + out_d   # pesos + biases
            total_params += params
            print(f"  {i+1:<6} {in_d:>8} → {out_d:>6}  {capa.name:<10}  {params:,}")
        print(f"{'─'*45}")
        print(f"  Total parámetros entrenables: {total_params:,}")
        print(f"{'─'*45}\n")


# ── DEMO 1: clasificación binaria ────────────────────────
print("\n🔵 DEMO 1: clasificación binaria (¿spam o no spam?)")
print("-" * 50)

np.random.seed(42)

red_binaria = (
    NeuralNetwork("ClasificadorSpam")
    .add_layer(DenseLayer(20,  64, "relu"))
    .add_layer(DenseLayer(64,  32, "relu"))
    .add_layer(DenseLayer(32,   1, "sigmoid"))
)

red_binaria.summary()

X_emails = np.random.randn(5, 20)   # 5 emails, 20 features cada uno
predicciones = red_binaria.predict(X_emails)

print("  Probabilidad de spam para 5 emails:")
for i, p in enumerate(predicciones.flatten()):
    etiqueta = "🔴 SPAM" if p > 0.5 else "🟢 OK"
    print(f"    Email {i+1}: {p:.4f}  →  {etiqueta}")


# ── DEMO 2: clasificación multiclase ─────────────────────
print("\n🟠 DEMO 2: clasificación multiclase (3 clases)")
print("-" * 50)

def softmax(x):
    """Convierte scores a probabilidades que suman 1."""
    e = np.exp(x - np.max(x, axis=1, keepdims=True))  # estabilidad numérica
    return e / e.sum(axis=1, keepdims=True)

np.random.seed(42)

red_multi = (
    NeuralNetwork("ClasificadorMulti")
    .add_layer(DenseLayer(10, 32, "relu"))
    .add_layer(DenseLayer(32, 16, "gelu"))
    .add_layer(DenseLayer(16,  3, "relu"))   # 3 neuronas = 3 clases
)

red_multi.summary()

X_test = np.random.randn(4, 10)
scores = red_multi.predict(X_test)
probs  = softmax(scores)

clases = ["Gato", "Perro", "Pájaro"]
print("  Predicciones (probabilidad por clase):")
for i, fila in enumerate(probs):
    clase_pred = clases[np.argmax(fila)]
    print(f"    Muestra {i+1}: {fila.round(3)} → {clase_pred}")


# ── DEMO 3: auditoría de formas en cada capa ─────────────
print("\n🔍 DEMO 3: rastreo de shapes capa por capa")
print("-" * 50)

X = np.random.randn(3, 10)
print(f"\n  Entrada: {X.shape}")
a = X
for i, capa in enumerate(red_multi.capas):
    a = capa.forward(a)
    print(f"  Tras capa {i+1} ({capa.name:>8}): {a.shape}")

print("\n✅ Ejecutado correctamente. Sigue con paso_05_entrenamiento.py")
