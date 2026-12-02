# Runs on Kaggle (attach the fct-resnet50-isic notebook + ISIC dataset, Internet ON,
# HF_TOKEN secret). Converts the 385 MB .weights.h5 (which also contains Adam
# optimizer state) into a ~65 MB float16 .npz of model weights only, verifies the
# predictions match, and uploads it to the Hugging Face Hub.
# NOTE: the model definition from model.py is prepended to this file before pushing.
import glob, os, sys, subprocess, h5py
from PIL import Image

HF_REPO = "Divijv8/dermseg-fct-resnet50"
H5 = glob.glob("/kaggle/input/**/fct_resnet50_final.weights.h5", recursive=True)[0]
NPZ = "/kaggle/working/fct_resnet50_fp16.npz"

# What's inside the 385 MB file?
with h5py.File(H5, "r") as f:
    def size(g):
        n = 0
        g.visititems(lambda k, v: None)
        def acc(name, obj):
            nonlocal n
            if isinstance(obj, h5py.Dataset): n += obj.size * obj.dtype.itemsize
        g.visititems(acc); return n
    for k in f.keys():
        print(f"h5 group {k!r}: {size(f[k])/1e6:.1f} MB" if isinstance(f[k], h5py.Group) else k)

m32 = load_model(H5)
w = m32.get_weights()
print("params:", sum(x.size for x in w), " tensors:", len(w))
def compact(x):
    # big conv/dense kernels -> float16; small tensors (bias, BatchNorm/LayerNorm stats)
    # and anything outside float16 range stay float32 (tiny, and fp16 would overflow)
    if x.ndim >= 2 and np.abs(x).max() < 6e4:
        return x.astype(np.float16)
    return x
np.savez_compressed(NPZ, **{f"w{i}": compact(x) for i, x in enumerate(w)})
print(f"NPZ size: {os.path.getsize(NPZ)/1e6:.1f} MB")

# Verify: fp32 vs fp16 predictions on real test images (+ dice vs ground truth)
imgs = sorted(glob.glob("/kaggle/input/**/ISIC2018_Task1-2_Training_Input/*.jpg", recursive=True))[-30:]
p32 = [predict_mask(m32, np.array(Image.open(p).convert("RGB"))) for p in imgs]
del m32
m16 = load_model(NPZ)
agree, d32, d16, maxdiff = [], [], [], 0.0
for p, (pr32, mk32) in zip(imgs, p32):
    pr16, mk16 = predict_mask(m16, np.array(Image.open(p).convert("RGB")))
    agree.append((mk32 == mk16).mean()); maxdiff = max(maxdiff, float(np.abs(pr32 - pr16).max()))
    gtp = glob.glob(f"/kaggle/input/**/{os.path.basename(p)[:-4]}_segmentation.png", recursive=True)
    if gtp:
        gt = np.array(Image.open(gtp[0]).convert("L").resize((224, 224), Image.NEAREST)) > 128
        dice = lambda m: 2 * (m & gt).sum() / (m.sum() + gt.sum() + 1e-7)
        d32.append(dice(mk32.astype(bool))); d16.append(dice(mk16.astype(bool)))
print(f"pixel agreement fp32 vs fp16: {np.mean(agree):.5f}  max prob diff: {maxdiff:.4f}")
print(f"dice vs GT on {len(d32)} imgs: fp32={np.mean(d32):.4f} fp16={np.mean(d16):.4f}")
assert np.mean(agree) > 0.999 and abs(np.mean(d32) - np.mean(d16)) < 0.002, "fp16 deviates too much — not uploading"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi
api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
api.upload_file(path_or_fileobj=NPZ, path_in_repo="fct_resnet50_fp16.npz",
                repo_id=HF_REPO, repo_type="model")
print("UPLOADED_OK")
