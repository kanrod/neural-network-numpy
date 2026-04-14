# ============================================================
# PASO 05 — Entrenamiento: Loss + Backprop + Gradient Descent
# Corre este archivo en VS Code con: python paso_05_entrenamiento.py
# ============================================================

import numpy as np

print("=" * 50)
print("PASO 05: Entrenamiento de la red")
print("=" * 50)

# ── Activaciones y derivadas ─────────────────────────────
def relu(x):         return np.maximum(0, x)
def relu_deriv(x):   return (x > 0).astype(float)
def sigmoid(x):      return 1 / (1 + np.exp(-x))
def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)

# ── Red simple con backpropagation ───────────────────────
class RedEntrenable:
    """
    Red de 2 capas con backpropagation manual.
    Arquitectura: input → hidden (relu) → output (sigmoid)
    Loss: Binary Cross-Entropy
    """

    def __init__(self, input_dim, hidden_dim, lr=0.01):
        np.random.seed(42)
        self.lr = lr

        # Pesos capa 1 (input → hidden)
        self.W1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dim))

        # Pesos capa 2 (hidden → output)
        self.W2 = np.random.randn(1, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros((1, 1))

    def forward(self, X):
        """Forward pass — guarda valores intermedios para backprop."""
        self.X  = X

        # Capa 1
        self.z1 = np.dot(X, self.W1.T) + self.b1
        self.a1 = relu(self.z1)

        # Capa 2
        self.z2 = np.dot(self.a1, self.W2.T) + self.b2
        self.a2 = sigmoid(self.z2)

        return self.a2

    def loss(self, y_pred, y_true):
        """Binary Cross-Entropy: penaliza predicciones alejadas de la verdad."""
        eps = 1e-8  # evita log(0)
        return -np.mean(y_true * np.log(y_pred + eps) +
                        (1 - y_true) * np.log(1 - y_pred + eps))

    def backward(self, y_true):
        """
        Backpropagation: calcula el gradiente de la loss
        respecto a cada peso usando la regla de la cadena.
        """
        m = y_true.shape[0]   # tamaño del batch

        # ── Gradiente capa de salida ──────────────────────
        # dL/dz2 = a2 - y  (derivada de BCE + sigmoid se simplifica)
        dz2 = self.a2 - y_true               # (m, 1)
        dW2 = np.dot(dz2.T, self.a1) / m    # (1, hidden)
        db2 = np.mean(dz2, axis=0, keepdims=True)

        # ── Gradiente capa oculta ─────────────────────────
        da1 = np.dot(dz2, self.W2)           # (m, hidden)
        dz1 = da1 * relu_deriv(self.z1)      # (m, hidden)
        dW1 = np.dot(dz1.T, self.X) / m     # (hidden, input)
        db1 = np.mean(dz1, axis=0, keepdims=True)

        # ── Actualizar pesos (Gradient Descent) ──────────
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=1000, log_cada=100):
        """Loop de entrenamiento completo."""
        historial = []
        for epoch in range(epochs):
            y_pred   = self.forward(X)
            l        = self.loss(y_pred, y)
            self.backward(y)
            historial.append(l)
            if epoch % log_cada == 0 or epoch == epochs - 1:
                acc = np.mean((y_pred > 0.5) == y) * 100
                print(f"  Epoch {epoch:>5} | Loss: {l:.4f} | Accuracy: {acc:.1f}%")
        return historial


# ── PROBLEMA XOR — el test clásico de redes neuronales ───
print("\n🧪 Problema XOR (no separable linealmente)")
print("-" * 50)
print("  Una neurona sola NO puede resolverlo.")
print("  Una red de 2 capas SÍ puede.\n")

X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_xor = np.array([[0],[1],[1],[0]],         dtype=float)

print("  Tabla XOR:")
for xi, yi in zip(X_xor, y_xor):
    print(f"    {int(xi[0])} XOR {int(xi[1])} = {int(yi[0])}")

print("\n  Entrenando red (4 hidden neurons, lr=0.1, 5000 epochs)...")
red = RedEntrenable(input_dim=2, hidden_dim=4, lr=0.1)
historial = red.train(X_xor, y_xor, epochs=5000, log_cada=1000)

print("\n  Predicciones finales:")
preds = red.forward(X_xor)
for xi, yi, pi in zip(X_xor, y_xor, preds):
    etiqueta = "✅" if (pi > 0.5) == yi else "❌"
    print(f"    {int(xi[0])} XOR {int(xi[1])} → pred={pi[0]:.4f}  real={int(yi[0])}  {etiqueta}")

print(f"\n  Loss inicial : {historial[0]:.4f}")
print(f"  Loss final   : {historial[-1]:.4f}")
mejora = (1 - historial[-1]/historial[0]) * 100
print(f"  Mejora       : {mejora:.1f}%")

print("\n✅ ¡Felicidades! Acabas de entrenar tu primera red neuronal desde cero.")
print("   Sigue con paso_06_github.md para subir esto a tu portfolio.")
