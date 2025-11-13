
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

# 📂 Carpeta para guardar checkpoints por época
CKPT_DIR = os.path.join(DATA_DIR, "uniformidad_ckpts")
os.makedirs(CKPT_DIR, exist_ok=True)

# 🎯 Umbral de early stopping (accuracy de validación)
TARGET_ACC = 0.95  # detener cuando val_acc >= 95%


def compute_ref_lab_mean(ref_folders=("good", "pergamino-seco")):
    labs = []
    for fol in ref_folders:
        d = os.path.join(DATASET_ROOT, fol)
        if not os.path.isdir(d):
            continue
        for p in glob.glob(os.path.join(d, "*"))[:300]:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                continue
            lab = bgr_to_lab(img)
            s = lab_stats(lab)
            labs.append([s["L_mean"], s["a_mean"], s["b_mean"]])
    if not labs:
        return None
    return np.array(labs, dtype=np.float32).mean(0)


def evaluate(model, dl, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, fb, yb in dl:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            pred = model(xb, fb).argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return correct / total if total else 0.0


def main(epochs=20, batch=32, lr=3e-4, img_size=224, num_workers=4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Usando dispositivo:", device)

    # === referencia de color del modelo matemático ===
    ref_lab = compute_ref_lab_mean()
    print("ref_lab:", ref_lab)

    # === dataloaders ===
    tr, va, te = make_dataloaders(
        MAPPING_YAML, batch, img_size, ref_lab, num_workers=num_workers
    )

    # === modelo + optimizador + scheduler + AMP ===
    model = EffNetUniformidad().to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = CosineAnnealingLR(opt, T_max=epochs)
    scaler = GradScaler()

    best = 0.0  # mejor accuracy de validación

    for ep in range(1, epochs + 1):
        model.train()
        pbar = tqdm(tr, desc=f"Epoch {ep}/{epochs}")
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        # ---------- ENTRENAMIENTO ----------
        for xb, fb, yb in pbar:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)

            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(device == "cuda")):
                logits = model(xb, fb)
                loss = cross_entropy(logits, yb)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running_loss += loss.item() * yb.size(0)
            preds = logits.argmax(1)
            running_correct += (preds == yb).sum().item()
            running_total += yb.size(0)

            pbar.set_postfix(loss=float(loss.item()))

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        sch.step()

        # ---------- VALIDACIÓN ----------
        acc = evaluate(model, va, device)
        print(
            f"Epoch {ep}/{epochs} | train_loss={train_loss:.4f} "
            f"acc={train_acc:.4f} | val_acc={acc:.4f}"
        )

        # ---------- GUARDAR CHECKPOINT DE ESTA ÉPOCA ----------
        ckpt = {
            "epoch": ep,
            "model": model.state_dict(),  # clave "model" igual que antes
            "ref_lab": ref_lab,           # clave "ref_lab" igual que antes
            "best_val": best,
        }
        ckpt_path = os.path.join(CKPT_DIR, f"uniformidad_epoch_{ep:03d}.pt")
        torch.save(ckpt, ckpt_path)

        # ---------- SI ES EL MEJOR, GUARDAR OUT_WEIGHTS ----------
        if acc > best:
            best = acc
            ckpt["best_val"] = best
            torch.save(ckpt, OUT_WEIGHTS)
            print(f"  ✅ Nuevo mejor modelo (val_acc={acc:.4f}) guardado en {OUT_WEIGHTS}")

        # ---------- EARLY STOPPING POR UMBRAL ----------
        if acc >= TARGET_ACC:
            print(
                f"🛑 Early stopping: val_acc={acc:.4f} >= {TARGET_ACC:.2f}. "
                "Se detiene el entrenamiento."
            )
            break

    # ---------- EVALUAR EN TEST CON EL MEJOR MODELO ----------
    if os.path.exists(OUT_WEIGHTS):
        best_state = torch.load(OUT_WEIGHTS, map_location=device)
        model.load_state_dict(best_state["model"])
        print(f"\n🔁 Cargando mejor modelo desde {OUT_WEIGHTS} para evaluar en test.")

    test_acc = evaluate(model, te, device)
    print(f"\n✅ Best Val acc: {best:.4f} | Test acc (mejor modelo): {test_acc:.4f}")


if __name__ == "__main__":
    main()
