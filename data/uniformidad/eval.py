import os, numpy as np, torch
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
from .dataset import make_dataloaders, DATA_DIR
from .model import EffNetUniformidad

PKG_DIR = os.path.dirname(__file__)
MAPPING_YAML = os.path.join(PKG_DIR, "mapping.yaml")
WEIGHTS = os.path.join(DATA_DIR, "uniformidad_weights.pt")
LABELS = ["Alta","Media","Baja"]

def main(batch=64, img_size=224, num_workers=4):
    ckpt = torch.load(WEIGHTS, map_location="cpu")
    ref_lab = ckpt.get("ref_lab", None)

    tr, va, te = make_dataloaders(MAPPING_YAML, batch=batch, img_size=img_size, ref_lab=ref_lab, num_workers=num_workers)
    model = EffNetUniformidad(); model.load_state_dict(ckpt["model"]); model.eval()

    y_true=[]; y_pred=[]
    with torch.no_grad():
        for xb, fb, yb in tqdm(te, desc="Evaluando"):
            logits = model(xb, fb)
            y_true.extend(yb.numpy().tolist())
            y_pred.extend(logits.argmax(1).numpy().tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(3)))
    print("Matriz de confusión (rows=verdad, cols=pred):\n", cm)
    print("\nReporte por clase:")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4))

if __name__ == "__main__":
    main()
