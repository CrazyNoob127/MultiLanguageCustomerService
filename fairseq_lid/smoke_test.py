import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lid_common as L
import torch

t0 = time.time()
task = L.build_task()
print("task ok", task.cfg.data, "labels:", L.labels_of(task))
task.load_dataset("train")
print("train dataset:", len(task.dataset("train")), "valid:", len((task.load_dataset("valid") or task.dataset("valid"))))
print("build task+data %.1fs" % (time.time() - t0))

t0 = time.time()
model = L.build_model(task)
print("model built %.1fs" % (time.time() - t0))
n = sum(p.numel() for p in model.parameters())
print("params %.1fM" % (n / 1e6))

ds, itr = L.build_loader(task, "train", batch_size=4)
batch = next(iter(itr))
print("batch keys", list(batch["net_input"].keys()), batch["net_input"]["source"].shape, batch["target"].shape)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()
b = L.move_to_device(batch, device)
with torch.no_grad():
    logits = model(**b["net_input"])
print("logits", logits.shape)
print("targets", L.targets_of(b)[:4])
