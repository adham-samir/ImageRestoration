import numpy as np


def salt_pepper(img, amount=0.02):
    out = img.copy()
    h, w = out.shape[:2]
    n = int(amount * h * w)
    # white dots
    for i in range(n // 2):
        y = np.random.randint(0, h)
        x = np.random.randint(0, w)
        out[y, x] = 255
    # black dots
    for i in range(n - n // 2):
        y = np.random.randint(0, h)
        x = np.random.randint(0, w)
        out[y, x] = 0
    return out


def gaussian(img, sigma=25):
    noise = np.random.normal(0, sigma, img.shape)
    out = img.astype(np.float64) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def speckle(img, sigma=0.2):
    noise = np.random.normal(0, sigma, img.shape)
    out = img.astype(np.float64) + img.astype(np.float64) * noise
    return np.clip(out, 0, 255).astype(np.uint8)
