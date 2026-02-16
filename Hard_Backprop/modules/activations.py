import numpy as np
from .base import Module


class ReLU(Module):
    """
    Applies element-wise ReLU function
    """

    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :return: array of the same size
        """
        return np.maximum(input, 0)

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :param grad_output: array of the same size
        :return: array of the same size
        """
        return grad_output * (input > 0)


class Sigmoid(Module):
    """
    Applies element-wise sigmoid function
    """

    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :return: array of the same size
        """
        self.output = 1 / (1 + np.exp(-input))
        return self.output

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :param grad_output: array of the same size
        :return: array of the same size
        """
        return grad_output * self.output * (1 - self.output)


class Softmax(Module):
    """
    Applies Softmax operator over the last dimension
    """

    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :return: array of the same size
        """
        shifted = input - np.max(input, axis=1, keepdims=True)
        self.output = np.exp(shifted) / \
            np.sum(np.exp(shifted), axis=1, keepdims=True)
        return self.output

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :param grad_output: array of the same size
        :return: array of the same size
        """
        # written by ChatGPT 5.2
        # prompt: Помоги мне написать градиент softmax с помощью матричного умножения.
        # Я уже понял, что есть два случая. Теперь хочу понять, как перейти к матричной нотации.

        y = self.output
        dot = np.sum(grad_output * y, axis=1, keepdims=True)  # (B, 1)
        return y * (grad_output - dot)


class LogSoftmax(Module):
    """
    Applies LogSoftmax operator over the last dimension
    """

    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :return: array of the same size
        """
        shifted = input - np.max(input, axis=1, keepdims=True)
        self.output = shifted - \
            np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return self.output

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :param grad_output: array of the same size
        :return: array of the same size
        """
        return grad_output - np.exp(self.output) * np.sum(grad_output, axis=1, keepdims=True)
