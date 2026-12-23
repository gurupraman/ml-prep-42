"""SGD, momentum, RMSProp and Adam written from scratch in NumPy.

Each optimizer keeps its own state and has one method: step(params, grads) -> new params.
These follow the same update rules as torch.optim (checked in step 2).
"""
import numpy as np


class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, w, g):
        return w - self.lr * g


class Momentum:
    """v = beta * v + g ;  w -= lr * v   (PyTorch's form of momentum)"""

    def __init__(self, lr, beta=0.9):
        self.lr, self.beta, self.v = lr, beta, None

    def step(self, w, g):
        self.v = g if self.v is None else self.beta * self.v + g
        return w - self.lr * self.v


class RMSProp:
    """s = rho * s + (1 - rho) * g^2 ;  w -= lr * g / (sqrt(s) + eps)"""

    def __init__(self, lr, rho=0.99, eps=1e-8):
        self.lr, self.rho, self.eps, self.s = lr, rho, eps, 0.0

    def step(self, w, g):
        self.s = self.rho * self.s + (1 - self.rho) * g**2
        return w - self.lr * g / (np.sqrt(self.s) + self.eps)


class Adam:
    """Momentum on the gradient (m) plus RMSProp on its square (v), both bias-corrected.

    m = b1 m + (1 - b1) g ;  v = b2 v + (1 - b2) g^2
    m_hat = m / (1 - b1^t) ;  v_hat = v / (1 - b2^t)
    w -= lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8, bias_correction=True):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.bias_correction, self.m, self.v, self.t = bias_correction, 0.0, 0.0, 0

    def step(self, w, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g**2
        if self.bias_correction:
            m_hat = self.m / (1 - self.b1**self.t)
            v_hat = self.v / (1 - self.b2**self.t)
        else:
            m_hat, v_hat = self.m, self.v
        return w - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
