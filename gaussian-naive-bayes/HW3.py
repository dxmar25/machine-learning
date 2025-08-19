import numpy as np
import pandas as pd
from typing import Tuple
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# read_data, get_df_shape, data_split are the same as HW2
def read_data(filename: str) -> pd.DataFrame:
    d = pd.read_csv(filename)
    df = pd.DataFrame(data=d)
    return df

class GaussianNaiveBayes:
    def __init__(self, eps=1e-6):
        self.classes = None
        self.mean = None
        self.var = None
        self.priors = None
        self.eps = eps  # small constant to avoid division by zero

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the Gaussian Naive Bayes model. Calculate the mean, variance, and prior probabilities for each class.
                             !!!!!ADD self.eps to self.var----> WHY?
        Parameters:
        X : np.ndarray
            The training features
        y : np.ndarray
            The training labels
            
        Returns:
        mean : np.ndarray
              The mean for each class
        var : np.ndarray
              The variance for each class
        priors : np.ndarray
              The prior probabilities for each class
        """
        ########################
        ## Your Solution Here ##
        ########################
        self.classes = np.unique(y)
        self.mean = np.array([])
        self.var = np.array([])
        self.priors = np.array([])

        for label in self.classes:
            indexs = np.where(y == label)
            for i in range(4):
                # feature_data = X[indexs, i].astype(float)
                feature_data = np.array(X[indexs, i].astype(float))

                mean = feature_data.mean()
                self.mean = np.append(self.mean, mean)
                var = feature_data.var() + self.eps
                self.var = np.append(self.var, var)
            
            prior = np.sum(y == label) / len(y)
            self.priors = np.append(self.priors, prior)

        self.mean = np.round(self.mean, decimals=3) # have to round values 
        self.var = np.round(self.var, decimals=3)
        # print(self.mean)
        # print(self.var)
        self.mean = self.mean.reshape(3, 4) # can not be a 1D array :(
        self.var = self.var.reshape(3,4)

        return self.mean, self.var, self.priors
        pass

    def gaussian_probability(self, x: np.ndarray, mu: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
        """
        Compute the Gaussian probability.

        Parameters:
        x : np.ndarray
            The input features
        mu : np.ndarray
            The mean values
        sigma2 : np.ndarray
            The variance values

        Returns:
        np.ndarray
            The Gaussian probabilities
        """
        ########################
        ## Your Solution Here ##
        ########################

        # probabilities = np.array([])
        # for (m, sigma) in zip(mu, sigma2):
        #     for i in range(4):
        #         prob = (1/np.sqrt(2 * np.pi * sigma[i])) * np.exp((-(x[i] - m[i]) ** 2)/(2 * sigma[i]))
        #         probabilities = np.append(probabilities, prob)

        # return probabilities.reshape(3, 4)
        # im kind of stupid lol

        return (1 / np.sqrt(2 * np.pi * sigma2)) * np.exp((-(x - mu) ** 2) / (2 * sigma2))
        
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions for given features using the trained Gaussian Naive Bayes model.
                              !!!!!!USE log in claculations------>WHY?
        Parameters:
        X : np.ndarray
            The features to predict

        Returns:
        np.ndarray
            The predicted classes
        """
        ########################
        ## Your Solution Here ##
        ########################

        prediction = np.array([])
        for i, x in enumerate(X):
            print(x)
            print(self.mean)
            print(self.var)
            array_index = i % 3
            prob = self.gaussian_probability(x, self.mean[array_index], self.var[array_index])
            print(prob)
            setosa_hat = np.prod(prob) * self.priors[0] 
            versicolor_hat = np.prod(prob) * self.priors[1] 
            virginica_hat = np.prod(prob) * self.priors[2] 

            chocen_one = np.argmax(np.array([setosa_hat, versicolor_hat, virginica_hat]))
            if chocen_one == 0:
                prediction = np.append(prediction, 'Setosa')
            elif chocen_one == 1:
                prediction = np.append(prediction, 'Versicolor')
            elif chocen_one == 2:
                prediction = np.append(prediction, 'Virginica')

        return prediction
        pass


def visualization(df: pd.DataFrame):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(35, 10))
    fig.suptitle("Data Visualization", fontsize=15)

    X = np.asarray(df.drop('variety', axis=1))
    x1, x2, x3, x4 = X.T[0], X.T[1], X.T[2], X.T[3]

    ax1.scatter(x1[:50], x2[:50], c='red')
    ax1.scatter(x1[50:100], x2[50:100], c='blue')
    ax1.scatter(x1[100:150], x2[100:150], c='green')
    ax1.set(xlabel='Sepal Length', ylabel='Sepal Width')

    ax2.scatter(x3[0:50], x4[0:50], c='red')
    ax2.scatter(x3[50:100], x4[50:100], c='blue')
    ax2.scatter(x3[100:150], x4[100:150], c='green')
    ax2.set(xlabel='Petal Length', ylabel="Petal Width")

    ax3.scatter(x1[:50]/x2[:50], x3[0:50]/x4[0:50], c='red')
    ax3.scatter(x1[50:100]/x2[50:100], x3[50:100]/x4[50:100], c='blue')
    ax3.scatter(x1[100:150]/x2[100:150], x3[100:150]/x4[100:150], c='green')
    ax3.set(xlabel='Sepal Length/Width', ylabel='Petal Length/Width')

    ax1.legend(['Iris-Setosa', 'Iris-Versicolor',
               'Iris-Virginica'], fontsize=15)
    ax2.legend(['Iris-Setosa', 'Iris-Versicolor',
               'Iris-Virginica'], fontsize=15)
    ax3.legend(['Iris-Setosa', 'Iris-Versicolor',
               'Iris-Virginica'], fontsize=15)

    plt.show()


# Testing
if __name__ == "__main__":
    def accuracy(y_true, y_pred):
        accuracy = np.sum(y_true == y_pred) / len(y_true)
        return accuracy

    # Read the data
    train_df = read_data("./iris_training_data.csv")
    test_df = read_data("./iris_testing_data.csv")

    # Visualization for you to understand the data, you can comment it out
    # visualization(train_df)

    # Data preprocessing
    train_features = train_df.drop('variety', axis=1).values
    train_labels = train_df['variety'].values

    test_features = test_df.drop('variety', axis=1).values
    test_labels = test_df['variety'].values

    # Get the number of features
    num_features = train_features.shape[1]

    # Initialize and train the Naive Bayes classifier
    nb = GaussianNaiveBayes()
    nb.fit(train_features, train_labels)

    # Make predictions on the test set
    test_predictions = nb.predict(test_features)

    # Calculate accuracy
    accuracy = accuracy(test_labels, test_predictions)
    print("Naive Bayes Classification Accuracy: {:.2f}%".format(
        accuracy * 100))