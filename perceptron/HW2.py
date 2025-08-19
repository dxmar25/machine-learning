import numpy as np
import pandas as pd
from typing import Tuple
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# read_data, get_df_shape, data_split are the same as HW2-kNN
def read_data(filename: str) -> pd.DataFrame:
    d = pd.read_csv(filename)
    df = pd.DataFrame(data=d)
    return df

def get_df_shape(df: pd.DataFrame) -> Tuple[int, int]:
    return df.shape

def data_split(
    features: pd.DataFrame, label: pd.Series, test_size: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train, X_test, y_train, y_test = train_test_split(features, label, test_size=test_size)
    return X_train, y_train, X_test, y_test


def extract_features_label(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:

    new_df = df[df['variety'].isin(['Versicolor', 'Virginica'])] # python is a strange language
    features = new_df[['sepal.length', 'sepal.width']]
    labels = new_df['variety'].map({'Versicolor': 0, 'Virginica': 1})

    return features, labels

class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.activation = self._unit_step_func
        self.weights = None
        self.bias = None

    def fit(self, X, y):

        self.weights = np.zeros(X.shape[1])
        self.bias = 0
        self.errors = [] # number of errors per epoch

        for i in range(self.epochs):
            error_count = 0
            for x, t in zip(X, y):
                y_result = self.predict(x)
                error = t - y_result
                self.weights += self.learning_rate * error * x # all weights
                self.bias += self.learning_rate * error # bias term 
                error_count += int((self.learning_rate * error) != 0.0)
            self.errors.append(error_count)

        return self.weights, self.bias

    def predict(self, X):

        net = np.dot(X, self.weights) + self.bias
        return self.activation(net)


    def _unit_step_func(self, x):

        return np.where(x >= 0, 1, 0)

# Testing
if __name__ == "__main__":
    def accuracy(y_true, y_pred):
        accuracy = np.sum(y_true == y_pred) / len(y_true)
        return accuracy
    
    df=read_data("iris.csv")  
    shape = get_df_shape(df)
    features, label = extract_features_label(df)
    X_train, y_train, X_test, y_test = data_split(features, label, test_size=0.2)
    X_train, y_train, X_test, y_test = X_train.values, y_train.values, X_test.values, y_test.values

    p = Perceptron(learning_rate=0.01, epochs=1000)
    p.fit(X_train, y_train)
    predictions = p.predict(X_test)

    print("Perceptron classification accuracy", accuracy(y_test, predictions))

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    plt.scatter(X_train[:, 0], X_train[:, 1], marker="o", c=y_train)

    x0_1 = np.amin(X_train[:, 0])
    x0_2 = np.amax(X_train[:, 0])

    x1_1 = (-p.weights[0] * x0_1 - p.bias) / p.weights[1]
    x1_2 = (-p.weights[0] * x0_2 - p.bias) / p.weights[1]

    ax.plot([x0_1, x0_2], [x1_1, x1_2], "k")

    ymin = np.amin(X_train[:, 1])
    ymax = np.amax(X_train[:, 1])
    ax.set_ylim([ymin, ymax])
    plt.show()

    # Plot the number of errors during each epoch
    plt.plot(range(1, p.epochs + 1), p.errors, marker='o')
    plt.xlabel('Epochs')
    plt.ylabel('Number of misclassifications')
    plt.title('Perceptron - Learning rate 0.1')
    plt.show()

    ##########
    ## Code for plot with different paramters. 
    ## Changed for different learning rates and different epochs
    ##########
    
    # df = read_data("iris.csv")
    # features, label = extract_features_label(df)
    # X_train, X_test, y_train, y_test = train_test_split(features, label, test_size=0.2)

    # X_train, X_test, y_train, y_test = X_train.values, X_test.values, y_train.values, y_test.values

    # learning_rate_values = [0.1, 0.5, 0.9]
    # epochs = 20

    # fig, ax = plt.subplots(figsize=(10, 6))
    # ax.scatter(X_train[:, 0], X_train[:, 1], marker="o", c=y_train)

    # for lr in learning_rate_values:
    #     p = Perceptron(learning_rate=lr, epochs=epochs)
    #     p.fit(X_train, y_train)

    #     # Plot the decision boundary
    #     x0_1 = np.amin(X_train[:, 0])
    #     x0_2 = np.amax(X_train[:, 0])
    #     x1_1 = (-p.weights[0] * x0_1 - p.bias) / p.weights[1]
    #     x1_2 = (-p.weights[0] * x0_2 - p.bias) / p.weights[1]

    #     ax.plot([x0_1, x0_2], [x1_1, x1_2], label=f"Learning Rate = {lr}")

    # ymin = np.amin(X_train[:, 1])
    # ymax = np.amax(X_train[:, 1])
    # ax.set_ylim([ymin, ymax])

    # ax.legend()
    # ax.set_title("Decision Boundaries for Different Learning Rates")
    # ax.set_xlabel("Feature 1")
    # ax.set_ylabel("Feature 2")

    # plt.show()

