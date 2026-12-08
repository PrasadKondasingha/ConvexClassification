# Standarize the entire dataset
def standarize(X, means, stds):

    standarized_data = []

    for row in X:
        new_row = standarize_row(row, means, stds)

        standarized_data.append(new_row)
    return standarized_data


# Augment bias
def augment_bias(X):
    return [row + [1.0] for row in X]


# Calculate mean and stadard deviation for all column
def fit_standardizer(X):
    N = len(X)  # Number of rows
    D = len(X[0])  # Number of columns

    means = []
    stds = []

    for j in range(D):
        # Calculate mean for current column
        mean = calculate_mean(X, j, N)
        means.append(mean)

        # Calculate standard deviation for current column
        std = calculate_std(X, j, N, mean)

        # Avoid division by Zero
        if std == 0:
            std = 1.0

        stds.append(std)

    return means, stds


# Standarize one row
def standarize_row(row, means, stds):
    new_row = []

    for j in range(len(row)):
        value = row[j]
        mean = means[j]
        std = stds[j]

        new_value = standarize_value(value, mean, std)

        new_row.append(new_value)

    return new_row


# Standarize one value
def standarize_value(value, mean, std):
    return (value - mean) / std


# Calculate the mean (average) of a column
def calculate_mean(X, column, N):
    total = 0
    for i in range(N):
        total += X[i][column]

    mean = total / N

    return mean


# Calculate the standard deviation of a column
def calculate_std(X, column, N, mean):

    total = 0

    for i in range(N):
        difference = X[i][column] - mean
        total += difference**2

    variance = total / N
    std = variance**0.5

    return std
