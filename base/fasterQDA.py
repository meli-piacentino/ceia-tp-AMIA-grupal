import numpy as np
import numpy.linalg as LA

from base.qda import TensorizedQDA


class FasterQDA(TensorizedQDA):

    def _predict_log_conditionals(self, X):

        # Center all observations for each class
        unbiased_X = X - self.tensor_means

        # Compute the quadratic product
        inner_prod = (
            unbiased_X.transpose(0, 2, 1)
            @ self.tensor_inv_cov
            @ unbiased_X
        )

        # Extract the diagonal for each class
        inner_prod_diag = np.diagonal(
            inner_prod, axis1=1, axis2=2
        )

        # Compute the log determinant for each class
        log_det = 0.5 * np.log(LA.det(self.tensor_inv_cov))
        log_det = log_det.reshape(-1, 1)

        # Compute log conditional probabilities (up to a constant)
        return log_det - 0.5 * inner_prod_diag

    def predict(self, X):

        # Compute log posterior scores for all observations
        log_posteriori = (
            self.log_a_priori.reshape(-1, 1)
            + self._predict_log_conditionals(X)
        )

        # Select the most probable class for each observation
        y_hat = np.argmax(log_posteriori, axis=0)

        # Return predictions as a row vector
        return y_hat.reshape(1, -1)