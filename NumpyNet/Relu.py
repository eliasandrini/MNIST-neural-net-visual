import numpy as np

class Relu:
    """
    ReLU activation function implementation.
    """
    def forward(self, input):
        """
        Forward pass applying ReLU activation.
        Caches input for use in backward pass.
        """
        output = np.copy(input)
        self.less_than_zero = output < 0
        output[self.less_than_zero] = 0
        return output

    def backward(self, dL):
        """
        Backward pass computing the gradient of the loss with respect to the input.
        """
        return dL * (1 - self.less_than_zero)
