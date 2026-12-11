"""
QDA, TensorizedQDA, FasterQDA y EfficientQDA
============================================

Guía de estudio comentada para el TP de Análisis Matemático para IA.

OBJETIVO DE ESTE ARCHIVO
------------------------
Este archivo conserva la estructura y las operaciones del código del TP,
pero agrega comentarios paso a paso para explicar qué hace cada método,
qué datos selecciona y qué dimensiones (shapes) se esperan.

Convención utilizada en el TP:
    X.shape = (p, n)
        p = cantidad de características por observación.
        n = cantidad de observaciones.

    y.shape = (1, n)
        Una etiqueta por observación.

Para el dataset Letters:
    p = 16 características.
    k = 26 clases (letras A-Z).
    El valor de n depende de cuántas observaciones se estén usando
    (por ejemplo, entrenamiento o prueba).

IMPORTANTE:
- Este archivo está pensado para estudiar el código.
- QDA y TensorizedQDA contienen la implementación que se está explicando.
- FasterQDA y EfficientQDA conservan los marcadores NotImplementedError
  del código compartido: todavía deben implementarse en los puntos 3 y 6.
- Los comentarios con ejemplos de dimensiones suponen Letters (p=16, k=26).
"""

import numpy as np
import numpy.linalg as LA

from base.bayesian import BaseBayesianClassifier


class QDA(BaseBayesianClassifier):
    """
    QDA: Quadratic Discriminant Analysis.

    QDA aprende parámetros estadísticos separados para cada clase:
      1. La media de las características de esa clase.
      2. La matriz de covarianza inversa de esa clase.

    Después, al recibir una observación nueva, calcula un puntaje para cada
    clase y selecciona la clase con el puntaje más alto.

    Esta clase hereda de BaseBayesianClassifier. Entre otras cosas, hereda
    fit() y predict(). El predict() heredado procesa las observaciones una
    por una: recorre las columnas de X y llama a _predict_one() para cada una.
    """

    def _fit_params(self, X, y):
        """
        Calcula los parámetros que QDA necesita durante la predicción.

        Entradas:
            X: matriz de características, shape (p, n).
            y: etiquetas, shape (1, n).

        En Letters:
            X tiene 16 filas (características).
            Cada columna representa una observación.
            y indica a qué letra pertenece cada columna.
        """

        # ---------------------------------------------------------------
        # 1) CALCULAR LA MATRIZ DE COVARIANZA INVERSA DE CADA CLASE
        # ---------------------------------------------------------------

        self.inv_covs = [
            LA.inv(
                np.cov(
                    X[:, y.flatten() == idx],
                    bias=True
                )
            )
            for idx in range(len(self.log_a_priori))
        ]

        # Desarmemos la comprensión de lista anterior:
        #
        # range(len(self.log_a_priori))
        #   Recorre los índices de las clases.
        #   Si Letters tiene 26 clases, idx toma los valores 0, 1, ..., 25.
        #
        # y.flatten()
        #   Convierte y desde shape (1, n) a shape (n,).
        #   Esto permite comparar cada etiqueta individualmente.
        #
        # y.flatten() == idx
        #   Construye una máscara booleana de longitud n.
        #   True significa que esa observación pertenece a la clase idx.
        #   False significa que pertenece a otra clase.
        #
        # X[:, y.flatten() == idx]
        #   El ":" selecciona todas las filas: las p características.
        #   La máscara selecciona solamente las columnas de la clase idx.
        #   Resultado: una matriz con todas las características de las
        #   observaciones que pertenecen a esa clase.
        #
        # np.cov(..., bias=True)
        #   Calcula la matriz de covarianza de las observaciones seleccionadas.
        #   Con p características, la matriz resultante tiene shape (p, p).
        #   En Letters: (16, 16).
        #
        # LA.inv(...)
        #   Calcula la inversa de esa matriz de covarianza.
        #   También tiene shape (p, p), es decir, (16, 16) en Letters.
        #
        # La comprensión de lista repite todo lo anterior una vez por clase.
        #
        # Resultado final:
        #   self.inv_covs es una LISTA con k matrices.
        #   Cada matriz tiene shape (p, p).
        #   En Letters: 26 matrices de (16, 16).
        #
        # Es decir, hay una matriz de covarianza inversa por letra.
        #
        # Nota:
        #   y debe contener etiquetas codificadas como índices consecutivos
        #   desde 0 hasta k-1, porque esos son los índices que recorre el for.

        # ---------------------------------------------------------------
        # 2) CALCULAR EL VECTOR DE MEDIAS DE CADA CLASE
        # ---------------------------------------------------------------

        self.means = [
            X[:, y.flatten() == idx].mean(axis=1, keepdims=True)
            for idx in range(len(self.log_a_priori))
        ]

        # Esta segunda comprensión de lista vuelve a recorrer las clases.
        #
        # X[:, y.flatten() == idx]
        #   Selecciona exactamente las observaciones de la clase idx.
        #   Su shape es (p, cantidad_de_observaciones_de_esa_clase).
        #
        # .mean(axis=1, keepdims=True)
        #   Calcula un promedio por fila.
        #
        # ¿Por qué axis=1?
        #   X está organizado como (p, n):
        #       filas    = características
        #       columnas = observaciones
        #
        #   axis=1 hace el promedio a través de las columnas, es decir,
        #   promedia las observaciones para cada característica.
        #
        #   Así obtenemos:
        #       media de x-box para esa clase,
        #       media de y-box para esa clase,
        #       media de width para esa clase,
        #       ...
        #       media de yegvx para esa clase.
        #
        # ¿Por qué keepdims=True?
        #   Mantiene el resultado como una columna de shape (p, 1),
        #   en vez de convertirlo en un vector plano de shape (p,).
        #
        # Resultado final:
        #   self.means es una LISTA con k vectores.
        #   Cada vector tiene shape (p, 1).
        #   En Letters: 26 vectores de shape (16, 1).
        #
        # IMPORTANTE:
        #   No se obtiene un vector por observación.
        #   Se obtiene UN vector promedio por clase.
        #   Por eso, para 26 clases hay 26 vectores de medias.

    def _predict_log_conditional(self, x, class_idx):
        """
        Calcula el puntaje condicional logarítmico de UNA observación
        x respecto de UNA clase específica (class_idx).

        Entradas:
            x: una observación, shape (p, 1).
            class_idx: índice de la clase que se está evaluando.

        Salida:
            Un puntaje escalar para esa clase.
        """

        # Busca la matriz de covarianza inversa de la clase elegida.
        #
        # self.inv_covs es una lista:
        #   self.inv_covs[0] -> matriz de la clase 0.
        #   self.inv_covs[1] -> matriz de la clase 1.
        #   ...
        #
        # En Letters, inv_cov tiene shape (16, 16).
        inv_cov = self.inv_covs[class_idx]

        # Resta a la observación nueva el promedio de la clase elegida.
        #
        # x:                         (p, 1)
        # self.means[class_idx]:     (p, 1)
        # resultado unbiased_x:     (p, 1)
        #
        # La resta expresa cuánto se diferencia cada característica de x
        # respecto del promedio aprendido para esa clase.
        unbiased_x = x - self.means[class_idx]

        # Calcula el puntaje condicional utilizado por QDA.
        #
        # LA.det(inv_cov):
        #   Determinante de la matriz de covarianza inversa.
        #
        # unbiased_x.T:
        #   Transpone el vector (p, 1) y lo convierte en (1, p).
        #
        # Producto matricial:
        #   (1, p) @ (p, p) @ (p, 1) -> (1, 1).
        #
        # El resultado de ese producto es un escalar que resume la
        # diferencia entre la observación y la media, teniendo en cuenta
        # la covarianza de la clase.
        #
        # El método devuelve un único puntaje para class_idx.
        return (
            0.5 * np.log(LA.det(inv_cov))
            - 0.5 * unbiased_x.T @ inv_cov @ unbiased_x
        )


class TensorizedQDA(QDA):
    """
    TensorizedQDA hereda de QDA.

    La idea es agrupar los parámetros de todas las clases en tensores
    NumPy para poder calcular los puntajes de todas las clases en una
    operación matricial por observación.

    IMPORTANTE:
        Esta tensorización agrupa las CLASES.
        No elimina el recorrido de las OBSERVACIONES que hace el predict()
        heredado de BaseBayesianClassifier.
    """

    def _fit_params(self, X, y):
        """
        Primero calcula los mismos parámetros que QDA.
        Después agrupa las listas en tensores usando np.stack().
        """

        # super() llama al método _fit_params() de la clase padre: QDA.
        #
        # Por lo tanto, al terminar esta línea ya existen:
        #   self.inv_covs: lista de k matrices (p, p).
        #   self.means:    lista de k vectores (p, 1).
        super()._fit_params(X, y)

        # np.stack() apila todos los arreglos de la lista en una dimensión
        # nueva. No calcula promedios ni inversas: solamente los agrupa.
        #
        # Antes:
        #   self.inv_covs = [matriz_0, matriz_1, ..., matriz_(k-1)]
        #   Cada matriz tiene shape (p, p).
        #
        # Después:
        #   self.tensor_inv_cov tiene shape (k, p, p).
        #
        # En Letters:
        #   (26, 16, 16).
        self.tensor_inv_cov = np.stack(self.inv_covs)

        # Antes:
        #   self.means = [media_0, media_1, ..., media_(k-1)]
        #   Cada media tiene shape (p, 1).
        #
        # Después:
        #   self.tensor_means tiene shape (k, p, 1).
        #
        # En Letters:
        #   (26, 16, 1).
        self.tensor_means = np.stack(self.means)

    def _predict_log_conditionals(self, x):
        """
        Calcula los puntajes condicionales de UNA observación x para TODAS
        las clases en una operación matricial agrupada.

        Entrada:
            x: una observación, shape (p, 1).

        Salida:
            Un vector de k puntajes, uno por clase, shape (k,).

        Esta es la principal diferencia respecto del método de QDA:
        QDA calcula el puntaje de una clase por llamada; aquí se calculan
        los puntajes de todas las clases en una misma llamada.
        """

        # Resta la misma observación x a cada uno de los k vectores de medias.
        #
        # x:                  (p, 1)
        # tensor_means:       (k, p, 1)
        #
        # NumPy aplica broadcasting: reutiliza x para cada clase.
        #
        # Resultado:
        #   unbiased_x:       (k, p, 1)
        #
        # En Letters:
        #   (26, 16, 1).
        #
        # Cada bloque del resultado contiene las diferencias entre x
        # y la media de una clase distinta.
        unbiased_x = x - self.tensor_means

        # Cambia el orden de los ejes del tensor.
        #
        # Antes:
        #   unbiased_x.shape = (k, p, 1)
        #
        # transpose(0, 2, 1) conserva el eje 0 y cambia de lugar los ejes
        # 1 y 2:
        #
        # Después:
        #   (k, 1, p)
        #
        # Se necesita esta orientación para poder multiplicar cada vector
        # transpuesto por la matriz de covarianza inversa correspondiente.
        #
        # La expresión completa realiza productos matriciales por lotes:
        #
        #   (k, 1, p) @ (k, p, p) @ (k, p, 1)
        #                         |
        #                         v
        #                     (k, 1, 1)
        #
        # El primer eje k identifica la clase. NumPy realiza el producto
        # correspondiente dentro de cada clase.
        #
        # Resultado:
        #   inner_prod tiene shape (k, 1, 1).
        #
        # En Letters:
        #   (26, 1, 1).
        inner_prod = (
            unbiased_x.transpose(0, 2, 1)
            @ self.tensor_inv_cov
            @ unbiased_x
        )

        # LA.det(self.tensor_inv_cov) calcula un determinante por cada
        # matriz del tensor:
        #   (k, p, p) -> (k,)
        #
        # inner_prod.flatten() aplana:
        #   (k, 1, 1) -> (k,)
        #
        # No cambia los valores calculados: cambia la forma del arreglo.
        #
        # La resta se realiza elemento a elemento entre dos vectores de k
        # elementos. Así se obtiene un puntaje para cada clase.
        #
        # Resultado final:
        #   vector de shape (k,).
        #
        # En Letters:
        #   26 puntajes, uno por cada letra.
        return (
            0.5 * np.log(LA.det(self.tensor_inv_cov))
            - 0.5 * inner_prod.flatten()
        )

    def _predict_one(self, x):
        """
        Decide la clase de UNA observación.

        Este método reemplaza el _predict_one() de la clase base.
        En lugar de pedir el puntaje de cada clase mediante un recorrido,
        llama a _predict_log_conditionals(), que devuelve todos los
        puntajes juntos.
        """

        # self.log_a_priori:
        #   vector de k probabilidades a priori en escala logarítmica.
        #
        # self._predict_log_conditionals(x):
        #   vector de k puntajes condicionales para la observación x.
        #
        # La suma combina ambos vectores elemento a elemento.
        #
        # np.argmax(...) devuelve el índice del puntaje más alto:
        #   si el mayor está en la posición 0, predice la clase 0;
        #   si está en la posición 1, predice la clase 1;
        #   etc.
        #
        # Devuelve UN índice de clase para esta observación.
        return np.argmax(
            self.log_a_priori + self._predict_log_conditionals(x)
        )

    # ¿TensorizedQDA procesa todas las observaciones juntas?
    #
    # No. No implementa un predict() propio.
    # Por herencia utiliza predict() de BaseBayesianClassifier.
    # Ese predict() recorre las observaciones una por una y llama a
    # _predict_one() para cada columna de X.
    #
    # Entonces:
    #   - vectoriza/agrupa el cálculo sobre las k clases;
    #   - sigue recorriendo las n observaciones individualmente.


class FasterQDA(TensorizedQDA):
    """
    Clase reservada para el punto 3 del TP.

    Debe heredar los parámetros y cálculos tensorizados de TensorizedQDA,
    pero implementar un predict() que procese todas las observaciones
    en una sola operación, sin el for de observaciones heredado.

    La implementación todavía no está incluida en el código compartido.
    """

    def predict(self, X):
        # TODO TP - Punto 3:
        # Implementar la predicción conjunta de las n observaciones.
        #
        # Diferencia respecto de TensorizedQDA:
        #   TensorizedQDA recibe una observación en _predict_one() y el
        #   predict() heredado repite ese proceso n veces.
        #
        #   FasterQDA debe trabajar con X completo, no columna por columna.
        #
        # La consigna también pide analizar dónde aparece una matriz
        # intermedia de dimensiones n x n.
        raise NotImplementedError("Punto 3: implementar FasterQDA")


class EfficientQDA(TensorizedQDA):
    """
    Clase reservada para el punto 6 del TP.

    Debe implementar predict() para todas las observaciones, evitando
    materializar la matriz intermedia n x n que aparece en el enfoque
    anterior.

    La consigna indica utilizar la identidad:
        diag(A @ B) = sum(A * B.T, axis=1)

    La implementación todavía no está incluida en el código compartido.
    """

    def predict(self, X):
        # TODO TP - Punto 6:
        # Reimplementar la predicción conjunta usando la identidad de la
        # diagonal para calcular directamente los valores necesarios,
        # sin construir la matriz n x n completa.
        raise NotImplementedError("Punto 6: implementar EfficientQDA")
