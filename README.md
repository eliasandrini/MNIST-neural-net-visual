# MNIST-neural-net-visual
The idea of the repo is to visualize the decision process of the neural net by allowing to draw digits and see the change in values of the network neurons (represented with filled squares).
Currently the visualization only supports the Numpy version of the neural net, since the PyTorch model is way slower to train (due to the abstraction overhead being quite big for a model this small) and I still haven't completed the training and tested the model.

### TODOs
- allow visualization using both models for computation
- better visualization
- make it easier to change the model structure
- visualize the training (with the decreasing loss over the epochs)
- make ui to see images from the training/testing set and the predicted value of the network

---
### Requirements
- python
- numpy
- pytorch
- pickle
- tkinter
- numba

### Usage
I use the command `python3` but also `python` works.

Start by training the model you want:
```python3 train.py < |t|torch|b|both>```
- no argument trains the numpy model
- `t` or `torch` trains the pytorch model
- `b` or `both` trains both models

Then to visualize the network values changing use
```python3 live_view.py```
then you can start painting on the grid to write the number you want and see if the model recognize it. Press the "Clear" button on the left to start from an empty canvas.
