import os, torch, cv2, numpy as np, albumentations as A
from albumentations.pytorch import ToTensorV2
from .model import EffNetUniformidad
from .preprocess import preprocess_full
from .color import bgr_to_lab, lab_stats, image_deltaE00_to_ref
from .dataset import DATA_DIR

LABELS = ["Alta","Media","Baja"]
WEIGHTS = os.path.join(DATA_DIR, "uniformidad_weights.pt")

def predict(img_path, weights_path=WEIGHTS, img_size=224):
    ckpt = torch.load(weights_path, map_location="cpu")
    ref_lab = ckpt.get("ref_lab", None)
    model = EffNetUniformidad(); model.load_state_dict(ckpt["model"]); model.eval()

    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {img_path}")
    bgr = preprocess_full(bgr)

    lab = bgr_to_lab(bgr)
    Lstd = lab_stats(lab)["L_std"]
    dE   = image_deltaE00_to_ref(lab, np.array(ref_lab)) if ref_lab is not None else 0.0
    f = torch.tensor([[Lstd, dE]], dtype=torch.float32)

    aug = A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_REFLECT),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2()
    ])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = aug(image=rgb)["image"].unsqueeze(0)

    with torch.no_grad():
        logits = model(x, f)
        prob = torch.softmax(logits, 1).cpu().numpy()[0]
        k = int(np.argmax(prob))
    return {"class": LABELS[k], "probs": {LABELS[i]: float(prob[i]) for i in range(3)},
            "math_feats": {"sigma_L": float(Lstd), "deltaE00_ref": float(dE)}}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True, help="Ruta de la imagen a clasificar")
    ap.add_argument("--weights", default=WEIGHTS)
    args = ap.parse_args()
    print(predict(args.img, args.weights))
