import numpy as np
from abc import ABC, abstractmethod

class LearningRateSchedule(ABC):
    @abstractmethod
    def __call__(self, iteration: int) -> float:
        pass

class TimeDecayLR(LearningRateSchedule):
    def __init__(self, lambda_: float, s0: float = 1, p: float = 0.5):
        self.lambda_ = lambda_
        self.s0 = s0
        self.p = p

    def __call__(self, iteration: int) -> float:
        k = iteration
        return self.lambda_ * (self.s0 / (self.s0 + k)) ** self.p

class BaseDescent:
    def __init__(self):
        self.iteration = 0
        self.model = None
        self.w = None
        self.lr_schedule = None
    
    def step(self, X, y):
        gradient = self.compute_gradient(X, y)
        update = self.update_weights(gradient, self.iteration)
        self.iteration += 1
        return update
    
    def compute_gradient(self, X, y):
        return self.model.compute_gradients(X, y)
    
    @abstractmethod
    def update_weights(self, gradient, iteration: int) -> np.ndarray:
        pass

class VanillaGradientDescent(BaseDescent):
    def update_weights(self, gradient, iteration: int) -> np.ndarray:
        lr = self.lr_schedule(iteration)
        update = -lr * gradient
        self.w = self.w + update
        return update

class StochasticGradientDescent(BaseDescent):
    def __init__(self, batch_size: int = 50):
        super().__init__()
        self.batch_size = batch_size
    
    def compute_gradient(self, X, y):
        n = len(y)
        indices = np.random.randint(0, n, self.batch_size)
        X_batch = X[indices]
        y_batch = y[indices]
        return self.model.compute_gradients(X_batch, y_batch)
    
    def update_weights(self, gradient, iteration: int) -> np.ndarray:
        lr = self.lr_schedule(iteration)
        update = -lr * gradient
        self.w = self.w + update
        return update

class SAGDescent(BaseDescent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.grad_memory = None
        self.avg_grad = None
        self.n_samples = None

    def init_memory(self, X, y):
        self.n_samples = len(y)
        self.grad_memory = np.zeros((self.n_samples, X.shape[1]))
        self.avg_grad = np.zeros(X.shape[1])

    def step(self, X, y):
        if self.grad_memory is None:
            self.init_memory(X, y)

        j = np.random.randint(0, self.n_samples)

        X_j = X[j:j+1]
        y_j = y[j:j+1]
        new_grad_j = self.model.compute_gradients(X_j, y_j)
        old_grad_j = self.grad_memory[j]
        
        self.avg_grad += (new_grad_j - old_grad_j) / self.n_samples
        self.grad_memory[j] = new_grad_j
        
        update = self.update_weights(self.avg_grad, self.iteration)
        self.iteration += 1
        return update  

    def update_weights(self, gradient, iteration: int) -> np.ndarray:
        lr = self.lr_schedule(iteration)
        update = -lr * gradient
        self.w = self.w + update
        return update

class MomentumDescent(BaseDescent):
    def __init__(self, alpha: float = 0.9, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.velocity = None

    def init_velocity(self, shape):
        self.velocity = np.zeros(shape)

    def step(self, X, y):
        if self.velocity is None:
            self.init_velocity(X.shape[1])

        gradient = self.model.compute_gradients(X, y)
        lr = self.lr_schedule(self.iteration)
        self.velocity = self.alpha * self.velocity + lr * gradient

        update = -self.velocity
        self.w = self.w + update
        self.iteration += 1
        return update

    def update_weights(self, gradient, iteration: int) -> np.ndarray:
        lr = self.lr_schedule(iteration)
        update = -lr * gradient
        self.w = self.w + update
        return update

class Adam(BaseDescent):
    def __init__(self, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8, **kwargs):
        super().__init__(**kwargs)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None

    def init_moments(self, shape):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)

    def step(self, X, y):
        if self.m is None:
            self.init_moments(X.shape[1])

        gradient = self.model.compute_gradients(X, y)
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * (gradient ** 2)

        m_hat = self.m / (1 - self.beta1 ** (self.iteration + 1))
        v_hat = self.v / (1 - self.beta2 ** (self.iteration + 1))

        lr = self.lr_schedule(self.iteration)
        update = -lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
        self.w = self.w + update
        self.iteration += 1
        return update

    def update_weights(self, gradient, iteration: int) -> np.ndarray:
        lr = self.lr_schedule(iteration)
        update = -lr * gradient
        self.w = self.w + update
        return update
    