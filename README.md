# Práctica de redes neuronales — MNIST

Implementación y evaluación de diferentes arquitecturas de redes neuronales para la clasificación de dígitos manuscritos del conjunto de datos MNIST.

## Objetivo

Conocer el funcionamiento de las redes neuronales mediante una implementación manual con NumPy y el uso de librerías como PyTorch. Se realizan diferentes experimentos modificando las funciones de activación, los optimizadores, la tasa de aprendizaje, el tamaño del batch y el número de épocas, con el fin de evaluar el comportamiento de cada arquitectura.

## Tecnologías y librerías

- Python
- NumPy
- PyTorch
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab y CUDA

## Conjunto de datos

Se utilizan 60.000 imágenes en escala de grises del MNIST, de 28 × 28 píxeles, correspondientes a los dígitos del 0 al 9.

| Conjunto | Imágenes |
| --- | ---: |
| Entrenamiento | 50.000 |
| Validación | 10.000 |

Los píxeles se normalizan entre 0 y 1. La separación de los datos se realiza de forma estratificada utilizando una semilla de 42.

## Arquitecturas implementadas

### 1. Red neuronal multicapa (NumPy)

Implementación manual de la propagación hacia adelante, la retropropagación y la actualización de pesos y sesgos mediante operaciones matriciales y derivadas de las funciones de activación.

| Capa | Entradas | Salidas | Activación actual |
| --- | ---: | ---: | --- |
| Oculta 1 | 784 | 100 | ReLU |
| Oculta 2 | 100 | 50 | Tanh |
| Salida | 50 | 10 | Softmax |

- Inicialización de pesos mediante He y sesgos en cero.
- Funciones de activación implementadas: ReLU, Sigmoid, Tanh y Softmax.
- Función de pérdida: Categorical Cross-Entropy.
- Optimización mediante descenso de gradiente por mini-batches.
- Configuración actual: 40 épocas, batch de 128 y learning rate de 0.001.

### 2. Modelo sencillo (PyTorch)

Modelo de clasificación lineal sin capas ocultas, utilizado como referencia para comparar los resultados con las arquitecturas de mayor complejidad.

- Capa lineal de 784 entradas y 10 salidas.
- Optimizador Adam.
- Función de pérdida CrossEntropyLoss.
- Entrenamiento full-batch durante 80 épocas.
- Learning rate de 0.1.

### 3. Red neuronal convolucional (CNN)

Implementación mediante PyTorch para la extracción de características de las imágenes y su posterior clasificación. A diferencia de la red multicapa, las imágenes conservan inicialmente su estructura espacial.

| Capa | Dimensión de salida por imagen |
| --- | --- |
| Entrada | 1 × 28 × 28 |
| Conv2d (16 filtros, kernel 3 × 3) + ReLU | 16 × 28 × 28 |
| MaxPooling (2 × 2) | 16 × 14 × 14 |
| Conv2d (32 filtros, kernel 3 × 3) + ReLU | 32 × 14 × 14 |
| MaxPooling (2 × 2) | 32 × 7 × 7 |
| Flatten | 1.568 |
| Capa completamente conectada + Tanh | 100 |
| Salida lineal | 10 |

Las convoluciones utilizan stride de 1 y padding de 1. Las capas MaxPooling utilizan stride de 2. La arquitectura permite configurar las tres funciones de activación, seleccionar SGD o Adam e incorporar Dropout. Se utiliza CrossEntropyLoss sin aplicar Softmax explícitamente en la salida.

El entrenamiento se realiza mediante mini-batches, cálculo automático de gradientes y uso de GPU cuando CUDA está disponible.

## Resultados

Resultados almacenados en las salidas del notebook:

| Modelo | Accuracy de validación | Error de validación |
| --- | ---: | ---: |
| Red multicapa manual | 97.39 % | 2.61 % |
| Modelo sencillo | 92.08 % | 7.92 % |
| Red convolucional | 98.97 % | 1.03 % |

### Resultados de la CNN seleccionada

| Métrica | Entrenamiento | Validación |
| --- | ---: | ---: |
| Accuracy | 99.98 % | 98.97 % |
| Loss | 0.0018 | 0.0435 |
| Tasa de error | 0.02 % | 1.03 % |

La CNN presenta el mayor porcentaje de aciertos de las tres implementaciones. Durante las primeras épocas se observa una disminución considerable de la pérdida. Posteriormente, la pérdida de validación se estabiliza mientras la de entrenamiento continúa disminuyendo, lo que indica cierto sobreajuste.

### Configuración del experimento seleccionado

Según el registro de experimentos previo a la entrega:

| Hiperparámetro | Valor |
| --- | --- |
| Activaciones | ReLU – ReLU – Tanh |
| Optimizador | Adam |
| Learning rate | 0.001 |
| Batch size | 258 |
| Épocas | 20 |
| Dropout configurado | 0.2 |
| Semilla | 42 |

> **Nota de reproducibilidad:** las celdas actuales del notebook contienen 40 épocas, batch de 256 y learning rate de 0.0001, mientras que las salidas guardadas muestran 20 épocas. Los valores del experimento seleccionado proceden del registro previo y deben verificarse antes de repetirlo. Además, el método `forward` calcula `D1 = self.dropout(A3)` pero utiliza `A3` en la capa de salida, por lo que el Dropout no tiene efecto sobre las predicciones. Para activarlo, debe utilizarse `self.exit_layer_linear(D1)` y volver a evaluar el modelo; los resultados anteriores no demuestran su efecto.

## Ejecución del proyecto

1. Descargar o clonar el repositorio.
2. Abrir [Practica_redes_neruronales_ivan_trochez.ipynb](./Practica_redes_neruronales_ivan_trochez.ipynb) en Google Colab.
3. Subir los archivos MNIST a Google Drive siguiendo la estructura indicada a continuación.
4. Montar Google Drive desde el notebook.
5. Para la CNN, seleccionar **Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU**, si está disponible.
6. Ejecutar las celdas en orden. Reiniciar las semillas, métricas, modelo y optimizador antes de cada nuevo experimento.

### Estructura de los datos en Google Drive

```text
MyDrive/
└── Colab_Notebooks/
    └── data_set/
        ├── Image/
        │   └── train-images.idx3-ubyte
        └── Label/
            └── train-labels.idx1-ubyte
```

Si los archivos se encuentran en otra ubicación, modificar las variables `PATH_IMAGES` y `PATH_LABELS`.

## Evaluación de los modelos

- Evolución de la pérdida durante el entrenamiento y la validación.
- Evolución del accuracy en la CNN.
- Matriz de confusión e informe de clasificación en la red multicapa manual.
- Cálculo de la tasa de error.
- Generación de las 10.000 etiquetas predichas del conjunto de validación.

Los resultados corresponden al conjunto de validación extraído de las 60.000 imágenes de entrenamiento de MNIST. El notebook no carga un conjunto de prueba independiente, por lo que las métricas no deben presentarse como resultados de prueba.

## Autor

Iván Andrés Trochez Ramos
