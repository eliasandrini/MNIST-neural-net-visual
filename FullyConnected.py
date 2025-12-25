import numpy as np

class FullyConnected:
    """
    Implements a fully connected layer
    """
    def __init__(self, input_count, output_count, param_dict=None) -> None:
        """
        Initialize weights and biases using the given dictionary or the He method (if None is given).
        """
        if param_dict:
            self.weights = param_dict["weights"]
            self.biases = param_dict["biases"]
        else:
            self.weights = np.random.normal(loc=0.,scale=np.sqrt(2./input_count),size=(input_count,output_count))
            self.biases = np.zeros(output_count)

    def forward(self, input):
        """
        Perform the forward pass of the fully connected layer.
        Caches input for use in backward pass.
        """
        self.input = np.copy(input)
        return input @ self.weights + self.biases

    def input_gradients(self, dL):
        """
        Compute gradients of the loss with respect to the input.
        """
        return dL @ self.weights.T

    def weights_gradient(self, dL):
        """
        Compute gradients of the loss with respect to the weights.
        """
        return self.input.T @ dL

    def biases_gradient(self, dL):
        """
        Compute gradients of the loss with respect to the biases.
        """
        return np.sum(dL,axis=0)

    def parameter_count(self):
        """
        Compute the total number of parameters (weights and biases).
        """
        return np.size(self.weights) + np.size(self.biases)
