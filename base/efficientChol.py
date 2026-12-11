import numpy as np

from base.cholesky import TensorizedChol


class EfficientChol(TensorizedChol):
    def _predict_log_conditionals_batch(self, X):
        # Center every observation for every class: (classes, features, observations).
        centered_X = X - self.tensor_means

        # Apply the inverse Cholesky factors and sum over features.
        transformed = self.tensor_L_invs @ centered_X
        quadratic_form = np.sum(transformed ** 2, axis=1)

        return self.tensor_log_det[:, None] - 0.5 * quadratic_form

    def predict(self, X):
        log_posteriori = (
            self.log_a_priori[:, None]
            + self._predict_log_conditionals_batch(X)
        )
        return np.argmax(log_posteriori, axis=0).reshape(1, -1)
