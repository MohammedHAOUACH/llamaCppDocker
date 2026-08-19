# llamaCppDocker

Serveur d'inférence locale pour LLM basé sur [llama.cpp](https://github.com/ggml-org/llama.cpp), déployé via Docker Compose avec support GPU CUDA et API compatible OpenAI.

## 📋 Fonctionnalités

- **API OpenAI-compatible** — Compatible avec tout client OpenAI (langchain, litellm, Ollama clients, etc.)
- **Support multi-GPU** — Répartition du modèle sur plusieurs GPUs NVIDIA via tensor splitting
- **Flash Attention** — Calcul d'attention optimisé pour réduire la mémoire et accélérer l'inférence
- **Décodage spéculatif MTP** — Multi-Token Prediction pour accélérer la génération
- **Cache KV quantifié** — Réduction de la mémoire avec quantification q4/q8 du cache (K+V unifiés)
- **Contexte étendu** — Support jusqu'à 256k tokens de contexte, avec checkpoints de contexte
- **Reasoning / Thinking** — Support des modèles à réflexion (format `deepseek`), budget de thinking configurable
- **Vision multimodale** — Support mmproj pour les modèles vision (Qwen-VL, LLaVA, etc.)
- **Configuration centralisée** — Toutes les variables de configuration dans un seul fichier `.env`

## 🚀 Démarrage rapide

### Prérequis

- [Docker](https://docs.docker.com/get-docker/) (v24+)
- [Docker Compose](https://docs.docker.com/compose/) (v2+)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Carte(s) GPU NVIDIA avec drivers CUDA

### Installation

```bash
# Cloner le repository
git clone https://github.com/comewelcome/llamaCppDocker.git
cd llamaCppDocker

# Copier le fichier de configuration
cp env.exemple .env

# Télécharger le modèle GGUF dans le dossier models/
mkdir -p models
# Voir la section Modèles ci-dessous
```

### Lancement

```bash
docker compose up -d
```

Le serveur est accessible sur `http://localhost:1234` (port configurable dans `.env`).

### Arrêt

```bash
docker compose down
```

## 📁 Structure du projet

```
.
├── docker-compose.yml    # Configuration Docker Compose
├── .env                  # Variables d'environnement (configuration active)
├── env.exemple           # Template de configuration de référence
├── .gitignore            # Fichiers exclus de Git
├── .dockerignore         # Fichiers exclus du build Docker
├── models/               # Modèles GGUF (non versionné)
│   ├── Qwen3.8-27B-UD-Q6_K_XL.gguf
│   └── mmproj-F16.gguf
└── cache/                # Cache Hugging Face (non versionné)
```

Des variantes de configuration par modèle sont conservées à la racine (`.env qwen38`, `.env ornith`, `.env agentworld`, ...) pour basculer d'un profil à l'autre.

## ⚙️ Configuration

Toutes les options de configuration se trouvent dans `.env`. Les valeurs ci-dessous correspondent à la configuration active par défaut (2x RTX 3090, Qwen3.8-27B).

### Modèle

| Variable | Défaut | Description |
|----------|--------|-------------|
| `MODEL` | `/models/Qwen3.8-27B-UD-Q6_K_XL.gguf` | Chemin vers le fichier GGUF dans le container |
| `MMPROJ` | `/models/mmproj-F16.gguf` | Projecteur multimodal (vide si pas de vision) |

### Performance et contexte

| Variable | Défaut | Description |
|----------|--------|-------------|
| `CTX_SIZE` | `262144` | Taille du contexte en tokens (256k max) |
| `GPU_LAYERS` | `-1` | Couches offloadées sur GPU (`-1` = toutes, `0` = CPU uniquement) |
| `THREADS` | `12` | Threads CPU pour l'inférence |
| `BATCH_SIZE` | `2048` | Taille du batch d'évaluation |
| `PARALLEL` | `4` | Nombre de requêtes parallèles simultanées |

### GPU

| Variable | Défaut | Description |
|----------|--------|-------------|
| `TENSOR_SPLIT` | `1,1` | Répartition multi-GPU (ex: `1,1` = équilibré sur 2 GPUs, `0.80,0.20` pour des GPU de tailles différentes) |

### Cache KV

| Variable | Défaut | Description |
|----------|--------|-------------|
| `KV_UNIFIED` | `1` | Unifier les caches K et V (meilleure efficacité mémoire) |
| `CACHE_TYPE_K` | `q8_0` | Quantification cache key (`q4_0`, `q8_0`, `f16`, `f32`) |
| `CACHE_TYPE_V` | `q8_0` | Quantification cache value (`q4_0`, `q8_0`, `f16`, `f32`) |

### Décodage spéculatif MTP

| Variable | Défaut | Description |
|----------|--------|-------------|
| `SPEC_TYPE` | `draft-mtp` | Type de décodage spéculatif (nécessite un modèle avec couche MTP) |
| `SPEC_DRAFT_N_MAX` | `2` | Tokens prédits max par le draft model |
| `SPEC_DRAFT_N_MIN` | `0` | Tokens prédits min par le draft model |
| `SPEC_DRAFT_P_MIN` | `0.0` | Seuil minimum de probabilité d'acceptation |

### Flash Attention

| Variable | Défaut | Description |
|----------|--------|-------------|
| `FLASH_ATTENTION` | `1` | Activer Flash Attention (`1` = activé, `0` = désactivé) |

### Vision multimodale

| Variable | Défaut | Description |
|----------|--------|-------------|
| `IMAGE_MIN_TOKENS` | `1024` | Tokens d'image minimum |
| `IMAGE_MAX_TOKENS` | `2048` | Tokens d'image maximum (augmenter pour les documents haute définition) |

### Context checkpoints

| Variable | Défaut | Description |
|----------|--------|-------------|
| `CTX_CHECKPOINT_N` | `4` | Nombre de checkpoints de contexte (permet de revenir en arrière dans la conversation sans re-prompting) |

### Reasoning / Thinking

| Variable | Défaut | Description |
|----------|--------|-------------|
| `REASONING` | `on` | Activer le mode reasoning (`on`, `off`) |
| `REASONING_FORMAT` | `deepseek` | Format de balisage du thinking (ex: `deepseek`) |
| `REASONING_BUDGET` | `4096` | Budget max en tokens pour la phase de réflexion |

### Génération (sampling)

> ⚠️ Les versions récentes de llama.cpp ne supportent plus les variables d'environnement pour le sampling : ces paramètres sont passés en flags CLI dans `docker-compose.yml`. Les valeurs par défaut du compose lisent `${VAR:-default}`, donc définir la variable dans `.env` suffit.

| Variable | Défaut | Description |
|----------|--------|-------------|
| `LLAMA_TEMP` | `0.6` | Température d'échantillonnage (0 = déterministe) |
| `TOP_K` | `20` | Nombre max de tokens considérés par prédiction |
| `TOP_P` | `0.95` | Seuil de probabilité cumulée |
| `REPEAT_PENALTY` | `1.00` | Pénalité de répétition (> 1 réduit la répétition) |
| `PRESENCE_PENALTY` | `1.5` | Pénalité de présence |

### Réseau et stockage

| Variable | Défaut | Description |
|----------|--------|-------------|
| `PORT` | `1234` | Port exposé sur l'hôte |
| `LLAMA_MODELS` | `./models` | Répertoire des modèles sur l'hôte |
| `LLAMA_CACHE` | `./cache` | Répertoire du cache Hugging Face sur l'hôte |

## 🔌 API OpenAI-compatible

Le serveur expose une API compatible OpenAI sur le port configuré.

### Completions (messages)

```bash
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama",
    "messages": [
      {"role": "user", "content": "Bonjour, comment ça va ?"}
    ],
    "temperature": 0.7,
    "max_tokens": 512
  }'
```

### Completions (completions legacy)

```bash
curl http://localhost:1234/v1/completions \
  -d '{
    "model": "llama",
    "prompt": "Explique le machine learning en une phrase:",
    "max_tokens": 128
  }'
```

### Streaming

```bash
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama",
    "messages": [{"role": "user", "content": "Liste 3 frameworks Python pour le ML"}],
    "stream": true
  }'
```

### Vision (image)

```bash
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama",
    "messages": [
      {"role": "user", "content": [
        {"type": "text", "text": "Que voit-tu sur cette image ?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
      ]}
    ],
    "max_tokens": 512
  }'
```

### Liste des modèles

```bash
curl http://localhost:1234/v1/models
```

## 🤖 Modèles disponibles

Le serveur accepte n'importe quel fichier GGUF. Les modèles présents dans `models/` :

| Modèle | Taille fichier | Notes |
|--------|---------------|-------|
| `Qwen3.8-27B-UD-Q6_K_XL.gguf` | 25,9 Go | **Actif** — dense, MTP, vision |
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | 31,5 Go | Q8 (meilleure qualité, plus lourd) |
| `Qwen3.6-27B-UD-Q5_K_XL.gguf` | 20,4 Go | Dense, MTP, vision |
| `Qwen3.6-27B-Q8_0.gguf` | 29,0 Go | Q8_0 |
| `ThinkingCap-Qwen3.6-27B-Q8_0.gguf` | 29,0 Go | Fine-tune orienté reasoning |
| `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf` | 30,6 Go | MoE (3B actifs), uncensored |
| `ornith-1.0-35b-MTP-Q8_0.gguf` | 37,8 Go | MTP, Q8_0 |
| `mmproj-F16.gguf` | 928 Mo | Projecteur vision (F16) |

### Télécharger un modèle depuis Hugging Face

```bash
# Installation de l'outil hf
pip install huggingface-hub

# Télécharger un modèle
huggingface-cli download <owner/repo> \
  <fichier.gguf> \
  --local-dir ./models
```

Puis mettre à jour la variable `MODEL` dans `.env`.

## 🖥️ Exemples de configuration

### Double GPU identique (2x RTX 3090 24Go) — config active

```env
GPU_LAYERS=-1
TENSOR_SPLIT=1,1
FLASH_ATTENTION=1
KV_UNIFIED=1
CACHE_TYPE_K=q8_0
CACHE_TYPE_V=q8_0
```

### Double GPU hétérogène (ex: RTX 3090 24Go + RTX 3060 12Go)

```env
GPU_LAYERS=-1
TENSOR_SPLIT=0.80,0.20
FLASH_ATTENTION=1
```

### GPU unique

```env
GPU_LAYERS=-1
TENSOR_SPLIT=
FLASH_ATTENTION=1
```

### CPU uniquement

```env
GPU_LAYERS=0
TENSOR_SPLIT=
FLASH_ATTENTION=0
```

### Mode performance (contexte réduit)

```env
CTX_SIZE=32768
BATCH_SIZE=4096
THREADS=16
GPU_LAYERS=-1
```

## 🐛 Dépannage

### NVIDIA: device or resource busy

```bash
# Vérifier si un processus utilise le GPU
nvidia-smi
# Tuer le processus bloquant si nécessaire
sudo fuser -v /dev/nvidia*
```

### NVIDIA Container Toolkit non installé

```bash
# Ubuntu/Debian
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.com/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Pas assez de VRAM

Réduisez `CTX_SIZE`, passez à un modèle plus petit (Q6 au lieu de Q8), ou passez le cache KV en `q4_0`.

### Le serveur ne démarre pas

```bash
# Vérifier les logs
docker compose logs -f llama-server
```

### Modifier la configuration à chaud

```bash
# Éditer .env puis redémarrer
docker compose restart llama-server
# Si changement de modèle (montage volume), force-recreate :
docker compose up -d --force-recreate
```

## 👁️ Modèles Vision (Multimodal)

Pour utiliser des modèles de vision (comme LLaVA, BakLLaVA ou Qwen-VL), vous devez spécifier un projecteur multimodal (`mmproj`).

1. Téléchargez le modèle GGUF et son fichier `mmproj` associé dans le dossier `models/`.
2. Modifiez les variables suivantes dans votre fichier `.env` :

```env
MODEL=/models/votre-modele-vision.gguf
MMPROJ=/models/mmproj-F16.gguf
```

3. Redémarrez le serveur :
```bash
docker compose up -d --force-recreate
```

## 📄 Licence

Ce projet utilise [llama.cpp](https://github.com/ggml-org/llama.cpp) sous licence MIT.

## 🔗 Ressources

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — Projet upstream
- [llama.cpp Server documentation](https://github.com/ggml-org/llama.cpp/blob/master/examples/server/README.md) — Documentation du serveur
- [Hugging Face GGUF models](https://huggingface.co/models?library=gguf) — Modèles GGUF disponibles
- [gguf.org](https://gguf.org) — Spécification du format GGUF
