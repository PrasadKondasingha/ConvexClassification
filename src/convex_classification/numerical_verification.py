def numerical_gradient(objective, w, eps=1e-5):
    gradient = []

    for j in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()

        w_plus[j] += eps
        w_minus[j] -= eps

        derivative = (objective(w_plus) - objective(w_minus)) / (2 * eps)

        gradient.append(derivative)

    return gradient
