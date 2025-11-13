import os, glob, yaml, random, torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from PIL import Image

from .preprocess import preprocess_full
from .color import bgr_to_lab, lab_stats, image_deltaE00_to_ref

# Rutas relativas al proyecto
PKG_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.abspath(os.path.join(PKG_DIR, ".."))       # data/
DATASET_ROOT = os.path.join(DATA_DIR, "dataset")              # data/dataset

def load_mapping(path_yaml):
    with open(path_yaml, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    label_to_idx = {"Alta":0, "Media":1, "Baja":2}
    folder_to_label = {}
    for level, folders in (raw or {}).items():
        for fol in (folders or []):
            folder_to_label[fol] = label_to_idx[level]
    return folder_to_label, label_to_idx

def imread_any(path: str):
    """
    Lee imagen de forma robusta:
    1) intenta cv2.imread (rápido)
    2) si falla (None), intenta PIL (soporta WebP, utf-8 en paths), y convierte a BGR
    Retorna np.ndarray BGR o None si no se pudo.
    """
    # normaliza path (Windows + utf-8)
    path = os.path.normpath(path)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    # Fallback a PIL
    try:
        with Image.open(path) as pil_im:
            pil_im = pil_im.convert("RGB")
            rgb = np.array(pil_im)  # HWC, RGB, uint8
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return bgr
    except Exception:
        return None

class UniformidadDS(Dataset):
    def __init__(self, mapping_yaml, img_size=224, ref_lab=None, ignore_unreadable=True):
        self.mapping_yaml = mapping_yaml
        self.folder_to_label, self.label_to_idx = load_mapping(mapping_yaml)
        self.samples=[]
        for folder, y in self.folder_to_label.items():
            d = os.path.join(DATASET_ROOT, folder)
            if not os.path.isdir(d): 
                continue
            for p in glob.glob(os.path.join(d, "*")):
                ext = p.lower()
                if any(ext.endswith(e) for e in (".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff")):
                    self.samples.append((p,y))
        random.shuffle(self.samples)

        self.ref_lab = ref_lab
        self.size = img_size
        self.ignore_unreadable = ignore_unreadable

        # Ajuste: usa GaussianNoise (compatible en todas las versiones recientes)
        self.aug = A.Compose([
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_REFLECT),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.02, scale_limit=0.05, rotate_limit=10, border_mode=cv2.BORDER_REFLECT, p=0.6),
            A.RandomBrightnessContrast(0.1,0.1,p=0.4),
            A.GaussNoise(var_limit=(5.0, 20.0), p=0.2),  # <- reemplazo de GaussNoise
            A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
            ToTensorV2()
        ])

    def __len__(self): 
        return len(self.samples)

    def _math_feats(self, img_bgr):
        lab = bgr_to_lab(img_bgr)
        s = lab_stats(lab)
        Lstd = s["L_std"]
        dE = image_deltaE00_to_ref(lab, self.ref_lab) if self.ref_lab is not None else 0.0
        return np.array([Lstd, dE], dtype=np.float32)

    def __getitem__(self, i):
        p, y = self.samples[i]
        bgr = imread_any(p)
        if bgr is None:
            if self.ignore_unreadable:
                # si no se puede leer, salta a otro índice
                j = (i + 1) % len(self.samples)
                p2, y2 = self.samples[j]
                bgr = imread_any(p2)
                if bgr is None:
                    # último intento: imagen negra dummy para no romper el batch
                    bgr = np.zeros((256,256,3), dtype=np.uint8)
                    y2 = y
                p, y = (p2, y2)
            else:
                raise FileNotFoundError(f"No se pudo leer la imagen: {p}")

        bgr = preprocess_full(bgr)
        feats = self._math_feats(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = self.aug(image=rgb)["image"]
        f = torch.from_numpy(feats)
        y = torch.tensor(y, dtype=torch.long)
        return x, f, y

def make_dataloaders(mapping_yaml, batch=32, img_size=224, ref_lab=None, num_workers=0):
    """
    num_workers=0 en Windows para evitar líos con multiprocessing y numpy.
    Sube a 2-4 si todo va bien.
    """
    ds = UniformidadDS(mapping_yaml, img_size, ref_lab)
    n=len(ds); n_tr=int(0.75*n); n_va=int(0.15*n); n_te=n-n_tr-n_va
    g = torch.Generator().manual_seed(42)
    tr, va, te = random_split(ds, [n_tr,n_va,n_te], generator=g)
    kw = dict(batch_size=batch, num_workers=num_workers, pin_memory=False)  # pin_memory False en CPU
    return (DataLoader(tr, shuffle=True,  **kw),
            DataLoader(va, shuffle=False, **kw),
            DataLoader(te, shuffle=False, **kw))
