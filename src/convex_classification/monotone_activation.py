import numpy as np
from ._validation import training_data, parameters, penalized, features

def activation(u):
    #Differentiable and nondecreasing activation function
    return 0.5+ (1/np.pi)*np.arctan(u)

def convex_loss(u, y):
    phi_star = 0.5*u + (u*np.arctan(u) - 0.5*np.log1p(u*u))/np.pi
    return -y*u + phi_star

class Model:
    def __init__(self, X, y, lam=1.0):
        self.X, labels = training_data(X, y, lam)
        self.lam = float(lam)
        self.classes_, labels = np.unique(labels, return_inverse=True)   # labels now 0..K-1
        K = len(self.classes_)
        if K < 2:
            raise ValueError("Need at least two classes")
        if K == 2:
            self.y = labels.astype(float)
            self.shape = (self.X.shape[1],)
        else:
            self.y = np.eye(K)[labels]
            self.shape = (self.X.shape[1], K)

    def project(self, w):
        return parameters(w, self.shape).copy()

    #Objective function
    def value(self, w):
        w = parameters(w, self.shape)
        return float(np.sum(convex_loss(self.X @ w, self.y)) + 0.5*self.lam*np.sum(w[:-1]**2))

    def gradient(self, w):
        w = parameters(w, self.shape)
        return self.X.T @ (activation(self.X @ w) - self.y) + self.lam*penalized(w)

    #Find the hessian-vector product
    def curvature(self, w):
        u = self.X @ parameters(w, self.shape)
        derivative = 1.0 / (np.pi * (1.0 + u*u))          #Derivative of activation function
        def matvec(v):
            v = parameters(v, self.shape)
            return self.X.T @ (derivative * (self.X @ v)) + self.lam * penalized(v)
        return matvec

    def hvp(self, w, v):
        return self.curvature(w)(v)

    def scores(self, w, X=None):
        X = self.X if X is None else features(X, self.X.shape[1])
        return X @ parameters(w, self.shape)

    def probabilities(self, w, X=None):
        p = activation(self.scores(w, X))
        return p if p.ndim == 1 else p/p.sum(axis=1, keepdims=True)

    def predict(self, w, X=None):
        u = self.scores(w, X)
        return (u >= 0).astype(int) if u.ndim == 1 else u.argmax(axis=1)