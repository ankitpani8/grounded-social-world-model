"""Kaggle smoke test for the GSWM pipeline.

Validates the orchestration loop BEFORE any phase code depends on it:
  1. internet works (pip install)   2. the repo clones
  3. the GPU(s) are visible to torch 4. transformers exposes V-JEPA 2
Writes /kaggle/working/provenance.json. Swap this entry for a real phase
script once Phase 0 is built.
"""
import json, os, subprocess, sys, datetime

REPO_URL = "https://github.com/ankitpani8/grounded-social-world-model.git"
WORK = "/kaggle/working"
prov = {"kind": "smoke_test", "utc": datetime.datetime.utcnow().isoformat()}

# 1 + 2: clone repo (validates internet + git)
try:
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, f"{WORK}/repo"], check=True)
    prov["repo_clone"] = "ok"
except Exception as e:
    prov["repo_clone"] = f"failed: {e}"

# 3: GPU visibility
try:
    import torch
    prov["torch"] = torch.__version__
    prov["cuda_available"] = torch.cuda.is_available()
    prov["device_count"] = torch.cuda.device_count()
    prov["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
except Exception as e:
    prov["torch_error"] = str(e)

# 4: V-JEPA 2 availability
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=True)
    import transformers
    prov["transformers"] = transformers.__version__
    from transformers import VJEPA2Model  # noqa: F401
    prov["vjepa2_importable"] = True
except Exception as e:
    prov["vjepa2_importable"] = False
    prov["transformers_error"] = str(e)

os.makedirs(WORK, exist_ok=True)
with open(f"{WORK}/provenance.json", "w") as f:
    json.dump(prov, f, indent=2)
print(json.dumps(prov, indent=2))
