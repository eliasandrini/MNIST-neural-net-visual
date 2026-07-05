import numpy as np

class Sigmoid:
    """
    Sigmoid activation function implementation.
    """
    def forward(self, input_data):
        """
        Forward pass applying Sigmoid activation.
        Caches input for use in backward pass.
        """
        output = 1 / (1 + np.exp(-input_data))
        self.output = output.copy()
        return output


    def backward(self, dL):
        """
        Backward pass computing the gradient of the loss with respect to the input.
        """
        return dL * self.output * (1 - self.output)