# Neural Network from Scratch — NumPy

Implementación completa de una red neuronal profunda usando **solo NumPy**, sin frameworks de alto nivel. Cada archivo es un paso autocontenido que puedes correr y entender independientemente.

## ¿Por qué sin frameworks?

Entender qué ocurre dentro de PyTorch o TensorFlow requiere conocer la matemática. Esta guía te lleva de la neurona individual a un loop de entrenamiento completo, implementando cada operación a mano.

## Estructura del proyecto

```
neural-network-numpy/
├── paso_01_neurona.py        # Neurona individual: dot product, bias, activación
├── paso_02_activaciones.py   # Sigmoid, ReLU, Tanh, GELU comparadas
├── paso_03_capa.py           # Capa densa con batch processing
├── paso_04_red_completa.py   # Clase NeuralNetwork configurable
├── paso_05_entrenamiento.py  # Loss + Backpropagation + Gradient Descent
├── requirements.txt
└── README.md
```

## Cómo correr cada paso

```bash
# Clonar el repo
git clone https://github.com/TU_USUARIO/neural-network-numpy.git
cd neural-network-numpy

# Instalar dependencia
pip install numpy

# Correr cada paso en orden
python paso_01_neurona.py
python paso_02_activaciones.py
python paso_03_capa.py
python paso_04_red_completa.py
python paso_05_entrenamiento.py
```

## Conceptos implementados

| Concepto | Archivo | Descripción |
|---|---|---|
| Neurona | `paso_01` | Suma ponderada + activación |
| Activaciones | `paso_02` | Sigmoid, ReLU, Tanh, GELU |
| Batch Processing | `paso_03` | Multiplicación matricial para N muestras |
| Red configurable | `paso_04` | Clase con `add_layer()` y `summary()` |
| Backpropagation | `paso_05` | Regla de la cadena, gradiente, XOR demo |

## Resultado del entrenamiento XOR

```
Epoch     0 | Loss: 0.6932 | Accuracy: 50.0%
Epoch  1000 | Loss: 0.4521 | Accuracy: 75.0%
Epoch  3000 | Loss: 0.0891 | Accuracy: 100.0%
Epoch  5000 | Loss: 0.0312 | Accuracy: 100.0%
```

## Tecnologías

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![NumPy](https://img.shields.io/badge/NumPy-only-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
