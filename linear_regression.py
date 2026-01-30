import numpy as np
from scipy.sparse.linalg import svds
from descents import TimeDecayLR  

class LinearRegression:
    def __init__(self, optimizer=None, tolerance: float = 1e-4, max_iter: int = 1000):
        self.optimizer = optimizer
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.loss_history = []
        self.w = None

    def fit(self, X, y):
        if self.optimizer is None:
            return self.fit_analytical(X, y)
        elif self.optimizer == "SVD":
            return self.fit_svd(X, y)
        else:
            return self.fit_gradient(X, y)

    def fit_svd(self, X, y, n_components=4):
        U, s, Vt = svds(X, k=n_components)
        Sigma_inv = np.diag(1 / s)
        self.w = Vt.T @ Sigma_inv @ U.T @ y
        return self

    def fit_analytical(self, X, y):
        self.w = np.linalg.pinv(X.T @ X) @ X.T @ y
        return self

    def fit_gradient(self, X, y):
        if self.w is None:
            self.w = np.zeros(X.shape[1])
        
        self.optimizer.w = self.w
        self.optimizer.model = self

        if self.optimizer.lr_schedule is None:
            self.optimizer.lr_schedule = TimeDecayLR(lambda_=0.01)
        
        self.loss_history = [self.compute_loss(X, y)]
        
        for iteration in range(self.max_iter):
            old_w = self.w.copy()
            update = self.optimizer.step(X, y)  
            self.w = self.optimizer.w  
            self.loss_history.append(self.compute_loss(X, y))
            
            if np.any(np.isnan(update)):
                break
            if np.linalg.norm(update) ** 2 < self.tolerance:
                break
        return self

    def predict(self, X):
        return X @ self.w
    
    def compute_loss(self, X, y):
        predictions = self.predict(X)
        return np.mean((predictions - y) ** 2)
    
    def compute_gradients(self, X, y):
        n = len(y)
        predictions = self.predict(X)
        error = predictions - y
        return (2/n) * X.T @ error
    