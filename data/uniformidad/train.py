import os, glob, cv2, numpy as np, torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.nn.functional import cross_entropy
from tqdm import tqdm
from .dataset import make_dataloaders, DATA_DIR, DATASET_ROOT
from .model import EffNetUniformidad
from .color import bgr_to_lab, lab_stats

PKG_DIR = os.path.dirname(__file__)
MAPPING_YAML = os.path.join(PKG_DIR, "mapping.yaml")
OUT_WEIGHTS  = os.path.join(DATA_DIR, "uniformidad_weights.pt")

def compute_ref_lab_mean(ref_folders=('good','pergamino-seco')):
    labs=[]
    for fol in ref_folders:
        d = os.path.join(DATASET_ROOT, fol)
        if not os.path.isdir(d): continue
        for p in glob.glob(os.path.join(d, "*"))[:300]:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None: continue
            lab = bgr_to_lab(img)
            s = lab_stats(lab)
            labs.append([s['L_mean'], s['a_mean'], s['b_mean']])
    if not labs: return None
    return np.array(labs, dtype=np.float32).mean(0)

def evaluate(model, dl, device):
    model.eval(); correct=total=0
    with torch.no_grad():
        for xb, fb, yb in dl:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            pred = model(xb, fb).argmax(1)
            correct += (pred==yb).sum().item()
            total   += yb.size(0)
    return correct/total if total else 0.0

def main(epochs=20, batch=32, lr=3e-4, img_size=224, num_workers=4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref_lab = compute_ref_lab_mean()
    tr, va, te = make_dataloaders(MAPPING_YAML, batch, img_size, ref_lab, num_workers=num_workers)
    model = EffNetUniformidad().to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = CosineAnnealingLR(opt, T_max=epochs)
    scaler = GradScaler()
    best=0.0

    for ep in range(1, epochs+1):
        model.train(); pbar = tqdm(tr, desc=f"Epoch {ep}/{epochs}")
        for xb, fb, yb in pbar:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast():
                loss = cross_entropy(model(xb, fb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            pbar.set_postfix(loss=float(loss.item()))
        sch.step()
        acc = evaluate(model, va, device)
        print(f"Val acc: {acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "ref_lab": ref_lab}, OUT_WEIGHTS)

    test_acc = evaluate(model, te, device)
    print(f"Best Val acc: {best:.4f} | Test acc: {test_acc:.4f}")

if __name__ == "__main__":
    main()
