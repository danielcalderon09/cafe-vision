import cv2
import numpy as np

def bgr_to_lab(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

def lab_stats(img_lab):
    L,a,b = cv2.split(img_lab)
    return {
        "L_mean": float(L.mean()), "L_std": float(L.std()+1e-6),
        "a_mean": float(a.mean()), "a_std": float(a.std()+1e-6),
        "b_mean": float(b.mean()), "b_std": float(b.std()+1e-6),
    }

def _hp_f(x):  # helper para ΔE00
    return np.deg2rad((np.rad2deg(x) + 360) % 360)

def deltaE00(lab1, lab2):
    L1,a1,b1 = lab1.astype(np.float64); L2,a2,b2 = lab2.astype(np.float64)
    kL=kC=kH=1.0
    C1=np.hypot(a1,b1); C2=np.hypot(a2,b2)
    Cm=(C1+C2)/2.0
    G=0.5*(1-np.sqrt((Cm**7)/(Cm**7+25**7)))
    a1p=(1+G)*a1; a2p=(1+G)*a2
    C1p=np.hypot(a1p,b1); C2p=np.hypot(a2p,b2)
    h1p=_hp_f(np.arctan2(b1,a1p)); h2p=_hp_f(np.arctan2(b2,a2p))
    dLp=L2-L1; dCp=C2p-C1p
    dhp=h2p-h1p
    dhp = dhp - 2*np.pi*(dhp> np.pi) + 2*np.pi*(dhp<-np.pi)
    dHp=2*np.sqrt(C1p*C2p)*np.sin(dhp/2)
    Lpm=(L1+L2)/2.0; Cpm=(C1p+C2p)/2.0
    hp = h1p+h2p
    hp = hp + 2*np.pi*(np.abs(h1p-h2p)>np.pi)*(hp<0)
    hp = hp - 2*np.pi*(np.abs(h1p-h2p)>np.pi)*(hp>=2*np.pi)
    hpm=hp/2.0
    T=1-0.17*np.cos(hpm- np.deg2rad(30)) + 0.24*np.cos(2*hpm) + 0.32*np.cos(3*hpm+ np.deg2rad(6)) - 0.20*np.cos(4*hpm- np.deg2rad(63))
    Sl=1+0.015*(Lpm-50)**2/np.sqrt(20+(Lpm-50)**2)
    Sc=1+0.045*Cpm
    Sh=1+0.015*Cpm*T
    Rt=-2*np.sqrt((Cpm**7)/(Cpm**7+25**7))*np.sin(np.deg2rad(60)*np.exp(-((np.rad2deg(hpm)-275)/25)**2))
    dE=np.sqrt((dLp/(kL*Sl))**2+(dCp/(kC*Sc))**2+(dHp/(kH*Sh))**2 + Rt*(dCp/(kC*Sc))*(dHp/(kH*Sh)))
    return float(dE)

def image_deltaE00_to_ref(img_lab, ref_lab_vec):
    s = lab_stats(img_lab)
    v = np.array([s["L_mean"], s["a_mean"], s["b_mean"]], dtype=np.float64)
    return deltaE00(v, ref_lab_vec)
