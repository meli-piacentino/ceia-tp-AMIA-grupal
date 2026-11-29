import numpy as np
import numpy.linalg as LA

from base.qda import TensorizedQDA


class EfficientQDA(TensorizedQDA):

    def _predict_log_conditionals_batch(self, X):

        # Center observations for each class
        unbiased_X = X - self.tensor_means

        # Define matrices A and B
        A = unbiased_X.transpose(0, 2, 1) @ self.tensor_inv_cov
        B = unbiased_X

        # Compute the diagonal using the Hadamard product
        inner_prod_diag = np.sum(
            A * B.transpose(0, 2, 1), axis=2
        )

        # Compute the log determinant for each class
        log_det = 0.5 * np.log(LA.det(self.tensor_inv_cov))
        log_det = log_det.reshape(-1, 1)

        # Compute log conditional densities (up to a constant)
        return log_det - 0.5 * inner_prod_diag

    def predict(self, X):

        # Compute discriminant scores for all observations
        log_posteriori = (
            self.log_a_priori.reshape(-1, 1)
            + self._predict_log_conditionals_batch(X)
        )

        # Select the most probable class for each observation
        y_hat = np.argmax(log_posteriori, axis=0)

        return y_hat.reshape(1, -1)