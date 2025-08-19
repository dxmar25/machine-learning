import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics # not using
from sklearn.model_selection import train_test_split # not using
from sklearn.linear_model import LinearRegression
from typing import Tuple, List
import sklearn.linear_model # not using

# Download and read the data.
def read_train_data(filename: str) -> pd.DataFrame:

    return pd.read_csv(filename)
pass

def read_test_data(filename: str) -> pd.DataFrame:

    return pd.read_csv(filename)
pass


# Prepare your input data and labels
def prepare_data(df_train: pd.DataFrame, df_test: pd.DataFrame) -> tuple:
    '''
        Separate input data and labels, remove NaN values. 
        Execute this for both dataframes.
        return tuple of numpy arrays(train_data, train_label, test_data, test_label).
        may use .dropna, 
    '''
    df_train_clean = df_train.dropna()
    df_test_clean = df_test.dropna()

    x_train = df_train_clean[['x']].values
    y_train = df_train_clean[['y']].values

    x_test = df_test_clean[['x']].values
    y_test = df_test_clean[['y']].values

    return x_train, y_train, x_test, y_test
pass

# Implement LinearRegression class
class LinearRegression:   
    def __init__(self, learning_rate=0.01, epoches=1000):        
        self.learning_rate = learning_rate
        self.iterations    = epoches
        self.W = None
        self.b = None
          
    # Function for model training         
    def fit(self, X, Y):
        # weight initialization
        self.N, self.n = X.shape     
        self.W = np.zeros((self.n, 1))          
        self.b = 0
        
        for i in range(self.iterations):
            predict = self.predict(X)
            error = Y - predict
            self.W = self.W + self.learning_rate * (np.dot(X.T, error) / self.N)
            self.b = self.b + self.learning_rate * np.mean(error)

        pass
      
    # output      
    def predict(self, X):
        return np.dot(X, self.W) + self.b


# Calculate and print the mean square error of your prediction
def MSE(y_test, pred):

    return metrics.mean_squared_error(y_test, pred)
    pass

if __name__ == "__main__":
   
    data_path_train   = "train2.csv"
    data_path_test    = "test.csv"
    df_train, df_test = read_train_data(data_path_train), read_test_data(data_path_test)


    train_X, train_y, test_X, test_y = prepare_data(df_train, df_test)
    r = LinearRegression(learning_rate=0.0001, epoches=10)
    # print(train_X)
    # print(train_y)
    r.fit(train_X, train_y)

    #print?
    print(df_train.head())
    print(df_test.head())

    # Make prediction with test set
    preds = r.predict(test_X)
    print(preds.shape)
    print(test_y.shape)
    # Calculate and print the mean square error of your prediction
    mean_square_error = MSE(test_y, preds[:,0])
    print(mean_square_error) # I added this

    # plot your prediction and labels, you can save the plot and add in the report
    plt.scatter(test_X,test_y, label='data')
    plt.plot(test_X, preds)
    plt.legend()
    plt.show()

    
