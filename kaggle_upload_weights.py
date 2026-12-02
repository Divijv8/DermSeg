# ─────────────────────────────────────────────────────────────────────────────
# Run this in a NEW Kaggle notebook (not on your PC — saves your bandwidth).
#
# Setup in the Kaggle notebook:
#   1. "Add Input" → Notebooks → your notebook "fct-resnet50-isic"
#   2. Settings → Internet: ON
#   3. Add-ons → Secrets → add HF_TOKEN  (a *write* token from
#      https://huggingface.co/settings/tokens)
#   4. Paste this whole file into one cell and run it.
# ─────────────────────────────────────────────────────────────────────────────
import glob, subprocess, sys, urllib.request

HF_REPO = "Divijv8/dermseg-fct-resnet50"   # change if your HF username differs
GITHUB_MODEL_PY = "https://raw.githubusercontent.com/Divijv8/DermSeg/main/model.py"

# 1) Locate the trained weights from the attached notebook output
cands = glob.glob("/kaggle/input/**/fct_resnet50_final.weights.h5", recursive=True)
assert cands, "Weights not found — did you attach the fct-resnet50-isic notebook as input?"
WEIGHTS = cands[0]
print("Weights:", WEIGHTS)

# 2) Smoke-test: does the deploy model.py load these weights and run?
urllib.request.urlretrieve(GITHUB_MODEL_PY, "/kaggle/working/model.py")
sys.path.insert(0, "/kaggle/working")
import numpy as np
from model import load_model, predict_mask

model = load_model(WEIGHTS)   # raises if layer names/shapes don't match
img_glob = glob.glob("/kaggle/input/**/ISIC_*.jpg", recursive=True)
if img_glob:
    from PIL import Image
    rgb = np.array(Image.open(img_glob[0]).convert("RGB"))
else:
    rgb = (np.random.rand(300, 400, 3) * 255).astype(np.uint8)
prob, mask = predict_mask(model, rgb)
print(f"OK — prob range [{prob.min():.3f}, {prob.max():.3f}], lesion px: {mask.mean():.1%}")

# 3) Upload to Hugging Face Hub
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi

api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
api.create_repo(HF_REPO, repo_type="model", exist_ok=True)
api.upload_file(path_or_fileobj=WEIGHTS,
                path_in_repo="fct_resnet50_final.weights.h5",
                repo_id=HF_REPO, repo_type="model")
print(f"Uploaded → https://huggingface.co/{HF_REPO}")
