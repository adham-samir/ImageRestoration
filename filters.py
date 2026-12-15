import cv2


def mean(img, k=5):
    return cv2.blur(img, (k, k))


def gaussian(img, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)


def median(img, k=5):
    return cv2.medianBlur(img, k)


def hist_eq(img):
    if len(img.shape) == 2:
        return cv2.equalizeHist(img)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = cv2.equalizeHist(y)
    out = cv2.merge((y, cr, cb))
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)
