# %% [markdown]
# # E3 en Google Colab: Chronos y Moirai sin entrenar en los conjuntos adicionales
#
# Completa la familia de contrastes en ETTh1, SDWPF y NOAA Kansas con la versión sin entrenar (cero disparos) de
# Chronos y Moirai, como prevé `src/e3_adicionales.py`: mismas ventanas de prueba que los demás modelos (2 orígenes por
# conjunto), contexto de 168 h y horizonte de 24 h. Unos 5 minutos de GPU en total.
#
# **Cómo correrlo:** Entorno de ejecución → Cambiar tipo de entorno → GPU (T4 basta) → Ejecutar todas. Aceptar el
# permiso de Google Drive. Si la celda 3 pide reiniciar la sesión, reiniciar y volver a ejecutar todas.

# %%
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% [markdown]
# ## 1. Google Drive, datos y código

# %%
import os, subprocess
from google.colab import drive
drive.mount("/content/drive")
BASE = "/content/drive/MyDrive/DL_viento"
CONJUNTOS = ["etth1", "sdwpf", "noaa_kansas"]
for c in CONJUNTOS:
    assert os.path.exists(f"{BASE}/datos/e3/{c}/panel.csv"), f"Falta {BASE}/datos/e3/{c}/panel.csv en Drive"
REPO = "/content/repo"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "e3",
                    "https://github.com/BetzyW/Deep-Learning-Wind.git", REPO], check=True)
if not os.path.islink(f"{REPO}/datos"):
    subprocess.run(["rm", "-rf", f"{REPO}/datos"], check=True)
    os.symlink(f"{BASE}/datos", f"{REPO}/datos")
print(subprocess.run(["git", "-C", REPO, "log", "-1", "--format=Código: %h %s"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## 2. Bibliotecas

# %%
# Chronos primero; uni2ts (Moirai) sin sus dependencias, como en el E2 (fija numpy 1.26, que no compila en Colab);
# después, numpy, pandas y scipy a las versiones del PC
!pip install -q chronos-forecasting
!pip install -q --no-deps uni2ts==2.0.0 einops==0.7.0 jaxtyping wadler_lindig gluonts hydra-core omegaconf antlr4-python3-runtime==4.9.3 python-dotenv lightning lightning-utilities torchmetrics toolz safetensors
!pip install -q numpy==2.4.6 pandas==3.0.6 scipy==1.17.1
import torch, numpy, pandas, platform
print("Python", platform.python_version(), "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| numpy", numpy.__version__, "| pandas", pandas.__version__)
# si numpy o pandas cambiaron de versión, Colab pide reiniciar la sesión: hacerlo y volver a ejecutar todas

# %% [markdown]
# ## 3. Correr (la salida queda en Drive: `DL_viento/resultados/e3/adicionales/{conjunto}/cero`)

# %%
import time
os.makedirs(f"{BASE}/logs", exist_ok=True)
log = f"{BASE}/logs/colab_cero_e3_{time.strftime('%Y%m%d_%H%M')}.log"
codigos = {}
with open(log, "w") as f:
    for m in ["Chronos", "Moirai"]:
        for c in CONJUNTOS:
            cmd = ["python", "-u", "src/preentrenados.py", m, "--config", f"configs/e3_{c}.json", "--etapa", "prueba",
                   "--salida", f"{BASE}/resultados/e3/adicionales/{c}/cero"]
            print(f"== {m} en {c}", flush=True); f.write(f"== {m} en {c}\n")
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for linea in proc.stdout:
                print(linea, end=""); f.write(linea); f.flush()
            codigos[(m, c)] = proc.wait()
print("Códigos de salida (0 = bien):", codigos)

# %% [markdown]
# ## 4. Empaquetar y descargar
# Descarga `cero_e3.zip` (también queda en `MyDrive/DL_viento/`). Pasarle el archivo a Claude en el PC.

# %%
import shutil
from google.colab import files
os.makedirs("/content/cero_e3", exist_ok=True)
for c in CONJUNTOS:
    shutil.copytree(f"{BASE}/resultados/e3/adicionales/{c}/cero", f"/content/cero_e3/{c}/cero", dirs_exist_ok=True)
shutil.copy(log, "/content/cero_e3/")
zip_ = shutil.make_archive(f"{BASE}/cero_e3", "zip", "/content/cero_e3")
print(zip_, os.path.getsize(zip_) // 1024, "KB")
files.download(zip_)
