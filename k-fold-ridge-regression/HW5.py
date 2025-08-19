import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from typing import Tuple, List

def MSE(y_test, pred):
    '''
        return the mean square error
    '''
    return metrics.mean_squared_error(y_test, pred)

def prepare_data(df_train: pd.DataFrame, df_test: pd.DataFrame) -> tuple:
    '''
        Separate input data and labels, remove NaN values. 
        Execute this for both dataframes.
        return tuple of numpy arrays(train_data, train_label, test_data, test_label).
    '''
    df_train_na_dropped = df_train.dropna()
    df_test_na_dropped = df_test.dropna()

    x_train = df_train_na_dropped['x'].to_numpy()
    x_train = x_train.reshape(x_train.shape[0], 1)

    y_train = df_train_na_dropped['y'].to_numpy()
    y_train = y_train.reshape(y_train.shape[0], 1)

    x_test  = df_test_na_dropped['x'].to_numpy()
    x_test = x_test.reshape(x_test.shape[0], 1)

    y_test  = df_test_na_dropped['y'].to_numpy()
    y_test = y_test.reshape(y_test.shape[0], 1)

    return x_train, y_train, x_test, y_test

# Download and read the data.
def split_data(filename: str, percent_train: float) -> pd.DataFrame:
    '''
        Given the data filename and percentage of train data, split the data
        into training and test data. 
    '''

    # df_train = pd.DataFrame()
    # df_test = pd.DataFrame()

    df_all_data = pd.read_csv(filename)

    df_train, df_test = train_test_split(df_all_data, train_size=percent_train, shuffle=False)

    # print("df_train")
    # print(df_train.shape)
    # print("df_test")
    # print(df_test.shape)

    return df_train, df_test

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
        # predictions = np.zeros([np.shape(X)[0], np.shape(X)[0]])

        return np.dot(X, self.W) + self.b

        # return predictions

class RidgeRegression(): 
      
    def __init__(self, learning_rate=.00001, iterations=1000, penalty=1) : 
          
        self.learning_rate = learning_rate         
        self.iterations = iterations         
        self.penalty = penalty 
          
    # Function for model training             
    def fit(self, X, Y) :       
        # weight initialization       
        self.N, self.n = X.shape     
        self.W = np.zeros((self.n, 1))          
        self.b = 0  

        # gradient descent learning   
          
        # calculate gradients       
 
        # update weights  

        for i in range(self.iterations):
            predict = self.predict(X)
            error = Y - predict
            self.W = self.W + (self.learning_rate * (np.dot(X.T, error) / self.N)) - (self.penalty * self.learning_rate * self.W)
            self.b = self.b + (self.learning_rate * np.mean(error)) - (self.penalty * self.learning_rate * self.W)


        pass    

    def predict(self, X):     
        # predictions = np.zeros([np.shape(X)[0], np.shape(X)[0]])

        ### YOUR CODE HERE
        return np.dot(X, self.W) + self.b
        # return predictions

def kFold(folds: int, data: pd.DataFrame):
    '''
        Given the training data, iterate through 10 folds and validate 
        10 different Ridge Regression models. 

        Returns:
            mse_avg - Float value of the average MSE between the models. 
            min_model - Integer index of the model with the minimum MSE in models[].
            models - List containing each RidgeRegression() object.
            min_mse - Float value of the minimum MSE. 
    '''   
    models = []
    mse = []

    regression_strength = [1, 0.5, 0.25, 0.1, 0.01, 2, 5, 10, 50, 100]

    kf = KFold(n_splits=folds, shuffle=False)
    for fold, (train_index, val_index) in enumerate(kf.split(data)):

        train_data = data.iloc[train_index]
        val_data = data.iloc[val_index]
        train_X, train_y, val_X, val_y = prepare_data(train_data, val_data)

        rd = RidgeRegression(learning_rate=.00001, iterations=1000, penalty=regression_strength[fold]) # with different hyperparams each fold ?
        rd.fit(train_X, train_y)

        rd_preds = rd.predict(val_X)
        rd_mean_square_error = MSE(val_y, rd_preds[:, :1])

        models.append(rd)
        mse.append(rd_mean_square_error)
        
    mseArr = np.array(mse)
    mse_avg = np.average(mseArr)
    min_model = np.argmin(mseArr)
    min_mse = np.min(mseArr)

    return mse_avg, min_model, models, min_mse


if __name__ == "__main__":

    data_path = "./data.csv"
    df_train, df_test = split_data(data_path, .80)
    
    train_X, train_y, test_X, test_y = prepare_data(df_train, df_test)
    lr = LinearRegression(learning_rate=0.0001, epoches=10)
    lr.fit(train_X, train_y)

    # Make prediction with test set
    lr_preds = lr.predict(test_X)

    # Calculate and print the mean square error of your prediction
    lr_mean_square_error = MSE(test_y, lr_preds[:, :1])
    print("Normal Linear Regression MSE:")
    print(lr_mean_square_error) 

    #plot your prediction and labels, you can save the plot and add in the report
    plt.scatter(test_X,test_y, label='data')
    plt.plot(test_X, lr_preds, color='purple')
    plt.legend()
    plt.show()

    # Ridge Regression
    rd = RidgeRegression()
    rd.fit(train_X, train_y)
    rd_preds = rd.predict(test_X)
    rd_mean_square_error = MSE(test_y, rd_preds[:, :1])
    print("Adding a regularizer : Ridge Regression MSE:")
    print(rd_mean_square_error)

    #plot your prediction and labels, you can save the plot and add in the report
    plt.scatter(test_X,test_y, label='data')
    plt.plot(test_X, rd_preds, color='black')
    plt.legend()
    plt.show()


    # df_train, df_test = split_data(data_path, .80)
    kFold_train_X, kFold_train_y, kFold_test_X, kFold_test_y = prepare_data(df_train, df_test)
    mse_avg, min_model, models, mse_min = kFold(10, df_train)
    best_model = models[min_model]

    print("KFold Ridge Regression Index:")
    print(min_model)
    
    print("KFold Ridge Regression MSE Average:")
    print(mse_avg)
    
    print("KFold Ridge Regression MSE Best Model:")
    print(mse_min)

    kFold_preds = best_model.predict(kFold_test_X)
    kFold_mean_square_error = MSE(kFold_test_y, kFold_preds[:, :1])

    print("Best KFold Model test MSE:")
    print(kFold_mean_square_error)

    plt.scatter(kFold_test_X,kFold_test_y, label='data')
    plt.plot(kFold_test_X, kFold_preds, color='red')
    plt.legend()
    plt.show()
    
    # Plot comparison
    plt.scatter(test_X, test_y, label='data')
    plt.plot(test_X, lr_preds, label='Linear Regression', color='purple')
    plt.plot(test_X, rd_preds, label='Ridge Regression', color='black')
    plt.plot(test_X, kFold_preds, label='K-fold Ridge Regression', color = "red")
    # plt.legend()
    plt.title('Comparison of Linear and K-fold Ridge Regression')
    plt.show()
    
   
