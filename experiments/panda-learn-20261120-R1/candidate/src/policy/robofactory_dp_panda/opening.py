import numpy as np


def view_descriptor(rgb):
    """A 24x32 average-pooled public overhead RGB at episode start."""
    if rgb.shape != (240,320,3) or rgb.dtype != np.uint8:
        raise ValueError('Unexpected overhead RGB')
    return rgb.reshape(24,10,32,10,3).mean((1,3),dtype=np.float32).ravel()/255.
