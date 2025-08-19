import numpy as np
import pandas as pd
from typing import Tuple
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split

# read_data, get_df_shape, data_split are the same as HW3
def read_data(filename: str) -> pd.DataFrame:
    d = pd.read_csv(filename)
    df = pd.DataFrame(data=d)
    return df

def extract_features_label(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    # Filter the dataframe to include only Setosa and Virginica rows
    filtered_df = df[df['variety'].isin(['Versicolor', 'Virginica'])]
    features = filtered_df[['sepal.length', 'sepal.width']]
    labels = filtered_df['variety'].map({'Versicolor': 0, 'Virginica': 1})
    return features, labels

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def function_derivative(z):
    fd = sigmoid(z)
    return fd * (1 - fd)

class NN:
    def __init__(self, features, hidden_neurons1, hidden_neurons2, output_neurons, learning_rate):
        self.features = features
        self.hidden_neurons1 = hidden_neurons1
        self.hidden_neurons2 = hidden_neurons2
        self.output_neurons = output_neurons
        self.learning_rate = learning_rate
        
        # Initialize weights
        self.V1 = np.random.randn(self.features, self.hidden_neurons1)
        self.V2 = np.random.randn(self.hidden_neurons1, self.hidden_neurons2)
        self.W = np.random.randn(self.hidden_neurons2, self.output_neurons)
        
        # Initialize biases
        self.V1_0 = np.zeros((self.hidden_neurons1))
        self.V2_0 = np.zeros((self.hidden_neurons2))
        self.W0 = np.zeros((self.output_neurons))
    
    def train(self, X, t, epochs=1000):
        costs = []
        for epoch in range(epochs):
            # Forward pass
            net_u1 = X.dot(self.V1) + self.V1_0
            H1 = sigmoid(net_u1)
            net_u2 = H1.dot(self.V2) + self.V2_0
            H2 = sigmoid(net_u2)
            net_z = H2.dot(self.W) + self.W0
            O = sigmoid(net_z)
            
            # Backpropagation pass
            error_output = O - t
          
            d_W = H2.T.dot(error_output * function_derivative(net_z))
            d_W0 = np.sum(error_output * function_derivative(net_z), axis=0)
           
            error_hidden_layer2 = error_output.dot(self.W.T) * function_derivative(net_u2)
            d_V2 = H1.T.dot(error_hidden_layer2)
            d_V2_0 = np.sum(error_hidden_layer2, axis=0)

            error_hidden_layer1 = error_hidden_layer2.dot(self.V2.T) * function_derivative(net_u1)
            d_V1 = X.T.dot(error_hidden_layer1)
            d_V1_0 = np.sum(error_hidden_layer1, axis=0)
            
            # Update weights and biases
            self.W -= self.learning_rate * d_W
            self.W0 -= self.learning_rate * d_W0
            self.V2 -= self.learning_rate * d_V2
            self.V2_0 -= self.learning_rate * d_V2_0
            self.V1 -= self.learning_rate * d_V1
            self.V1_0 -= self.learning_rate * d_V1_0
            
            # Find the cost function
            if epoch % 10 == 0:
                loss = np.square(np.subtract(t, O)).mean() 
                costs.append(loss)
                
        return costs
    
    def predict(self, X):
        net_u1 = X.dot(self.V1) + self.V1_0
        H1 = sigmoid(net_u1)
        net_u2 = H1.dot(self.V2) + self.V2_0
        H2 = sigmoid(net_u2)
        net_z = H2.dot(self.W) + self.W0
        O = sigmoid(net_z)
     
        return (O > 0.5).astype(int)
    
if __name__ == "__main__":
    def accuracy(t, y_pred):
        accuracy = np.sum(t == y_pred) / len(t)
        return accuracy

    # Read the data
    train_df = read_data("iris_training_data.csv")
    test_df = read_data("iris_testing_data.csv")
    
    X, t = extract_features_label(train_df)
    X_test, t_test = extract_features_label(test_df)

    t = t.values.reshape([len(t),1])
    t_test = t_test.values.reshape([len(t_test),1])
    
    # Create Neural Network class with an additional hidden layer
    nn = NN(features=2, hidden_neurons1=5, hidden_neurons2=5, output_neurons=1, learning_rate=0.01)

    # Train the network
    cost = nn.train(X, t)

    # Make predictions on the test data
    y_pred = nn.predict(X_test)

    # Evaluate the accuracy
    acc = accuracy(t_test, y_pred)
    print(acc)
    
    if isinstance(acc, pd.Series):
        acc = acc.values[0]

    plt.plot(cost)
    plt.xlabel('Number of Epochs')
    plt.ylabel('Cost')
    plt.title('Cost Vs Epochs')
    plt.text(len(cost) - 1, cost[-1], f'Accuracy: {acc:.2f}', horizontalalignment='right', verticalalignment='bottom')


    plt.show()
