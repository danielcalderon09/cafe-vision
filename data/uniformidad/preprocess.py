import cv2
import numpy as np

def denoise_color(img_bgr):
    # Filtro bilateral: reduce ruido preservando bordes
    return cv2.bilateralFilter(img_bgr, d=7, sigmaColor=75, sigmaSpace=75)

def gray_world_white_balance(img_bgr):
    # Balance de blancos Gray-World
    img = img_bgr.astype(np.float32)
    mB, mG, mR = img[...,0].mean(), img[...,1].mean(), img[...,2].mean()
    mGry = (mB + mG + mR) / 3.0 + 1e-6
    gB, gG, gR = mGry/mB, mGry/mG, mGry/mR
    img[...,0] *= gB; img[...,1] *= gG; img[...,2] *= gR
    return np.clip(img, 0, 255).astype(np.uint8)

def clahe_on_L(img_bgr):
    # Mejora de contraste perceptual solo en L*
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    Lc = clahe.apply(L)
    return cv2.cvtColor(cv2.merge([Lc,a,b]), cv2.COLOR_LAB2BGR)

def preprocess_full(img_bgr):
    # Secuencia: denoise -> balance de blancos -> CLAHE(L*)
    x = denoise_color(img_bgr)
    x = gray_world_white_balance(x)
    x = clahe_on_L(x)
    return x
