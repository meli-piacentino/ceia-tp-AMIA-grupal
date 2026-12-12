# Trabajo Práctico – Optimización de QDA

**Materia:** Matemática para Inteligencia Artificial  
**CEIA – FIUBA**

## Objetivo

El objetivo de este trabajo práctico es analizar y optimizar el algoritmo de Análisis Discriminante Cuadrático (QDA), buscando mejorar su eficiencia computacional tanto durante el entrenamiento como durante la predicción.

Para ello, se estudian dos estrategias principales:

- **Tensorización:** vectorización de operaciones mediante NumPy para eliminar ciclos explícitos sobre las clases y las observaciones.
- **Descomposición de Cholesky:** aprovechamiento de las propiedades de las matrices de covarianza para optimizar los cálculos matriciales.

## Modelos estudiados

| Modelo | Estrategia |
|---|---|
| `QDA` | Implementación original de referencia. |
| `TensorizedQDA` | Tensorización sobre las clases. |
| `FasterQDA` | Tensorización sobre las clases y las observaciones. |
| `EfficientQDA` | Optimización del cálculo de las formas cuadráticas mediante el producto de Hadamard. |
| `QDA_Chol1`, `QDA_Chol2`, `QDA_Chol3` | Variantes basadas en la descomposición de Cholesky. |
| `TensorizedChol` | Tensorización aplicada a Cholesky. |
| `EfficientChol` | Combinación de las estrategias de optimización. |

## Organización del repositorio

- **`TP_QDA.ipynb`:** notebook principal con la resolución de las consignas, desarrollos matemáticos, implementaciones, comprobaciones numéricas y análisis de resultados.
- **`base/`:** implementación de los clasificadores.
- **`utils/`:** funciones auxiliares para la carga de datasets y evaluación de performance.
- **`teoria/`:** notebooks complementarias con fundamentos teóricos y exploraciones de las operaciones de NumPy utilizadas durante el desarrollo.
- **notebooks_de_apoyo/`:** notebooks complementarias.

## Evaluación

Se analiza la equivalencia matemática y numérica entre las distintas implementaciones, utilizando los datasets Wine y Letters.

Asimismo, se compara la performance de los modelos considerando:

- Tiempo de entrenamiento.
- Tiempo de predicción.
- Consumo de memoria.
- Exactitud de las predicciones.

## Tecnologías utilizadas

Python, NumPy, SciPy, Pandas, Scikit-learn y Jupyter Notebook.

## Desarrollo del trabajo

La notebook principal constituye el punto de entrada al trabajo práctico y contiene el desarrollo de las consignas. Las notebooks complementarias permiten profundizar en los conceptos matemáticos y computacionales utilizados.

