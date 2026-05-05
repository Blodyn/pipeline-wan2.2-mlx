# Wan2.2 — Pipeline MLX pour Apple Silicon

Pipeline Python autonome pour la génération vidéo avec les modèles **Wan2.1** et **Wan2.2**, optimisé pour Apple Silicon via le framework [MLX](https://github.com/ml-explore/mlx).

Le projet expose une API Python simple (`orchestrator.py`) qui regroupe toutes les fonctionnalités — conversion de checkpoints PyTorch, quantification, génération texte-vers-vidéo (T2V), image-vers-vidéo (I2V) et texte+image-vers-vidéo (TI2V) — derrière un petit ensemble de fonctions `run_*` faciles à importer dans n'importe quel projet.

---

## Sommaire

- [Aperçu](#aperçu)
- [Modèles supportés](#modèles-supportés)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Utilisation](#utilisation)
  - [1. Conversion d'un checkpoint PyTorch vers MLX](#1-conversion-dun-checkpoint-pytorch-vers-mlx)
  - [2. Quantification (optionnelle)](#2-quantification-optionnelle)
  - [3. Génération texte-vers-vidéo (T2V)](#3-génération-texte-vers-vidéo-t2v)
  - [4. Génération image-vers-vidéo (I2V)](#4-génération-image-vers-vidéo-i2v)
  - [5. Utilisation des LoRAs](#5-utilisation-des-loras)
- [Paramètres avancés de `run_generate`](#paramètres-avancés-de-run_generate)
- [Briques de bas niveau](#briques-de-bas-niveau)
- [Architecture du pipeline](#architecture-du-pipeline)
- [Structure du projet](#structure-du-projet)

---

## Aperçu

Le pipeline prend en charge l'ensemble du cycle de vie d'un modèle Wan :

1. **Conversion** d'un checkpoint PyTorch officiel (Wan2.1 ou Wan2.2) au format MLX.
2. **Quantification** optionnelle (4 ou 8 bits) pour réduire l'empreinte mémoire.
3. **Génération vidéo** à partir d'un prompt texte (T2V), d'une image (I2V), ou des deux (TI2V).
4. **Application de LoRAs** pour personnaliser le style ou le comportement du modèle.

Le code détecte automatiquement le type de modèle (mono ou bi-modèle) à partir du contenu du dossier de checkpoint, ce qui permet d'utiliser la même fonction `run_generate` quel que soit le modèle ciblé.

---

## Modèles supportés

| Famille | Variante | Mode | Architecture |
|---------|----------|------|--------------|
| Wan2.1 | T2V 1.3B | Texte → Vidéo | Mono-modèle, 30 couches, dim=1536 |
| Wan2.1 | T2V 14B | Texte → Vidéo | Mono-modèle, 40 couches, dim=5120 |
| Wan2.2 | T2V 14B | Texte → Vidéo | **Bi-modèle** (high-noise + low-noise), dim=5120 |
| Wan2.2 | I2V 14B | Image → Vidéo | **Bi-modèle**, in_dim=36 |
| Wan2.2 | TI2V 5B | Texte+Image → Vidéo | Mono-modèle, dim=3072, VAE z=48 |

> Les modèles Wan2.2 14B utilisent une architecture **bi-modèle** : un transformer pour les pas à fort bruit, un autre pour les pas à faible bruit. La transition entre les deux est contrôlée par le paramètre `boundary` du config.

---

## Prérequis

- **Mac avec puce Apple Silicon** (M1, M2, M3, M4 ou supérieur).
- **macOS** récent.
- **Python ≥ 3.10**.
- Suffisamment de RAM unifiée selon le modèle visé (les variantes 14B nécessitent typiquement ≥ 32 Go ; la quantification 4 bits permet de réduire significativement ce besoin).

### Dépendances Python

```bash
pip install mlx numpy tqdm transformers pillow imageio imageio-ffmpeg
# Optionnel mais recommandé
pip install ftfy opencv-python
# Uniquement pour la conversion depuis un checkpoint PyTorch
pip install torch safetensors
```

Le tokenizer T5 utilisé par Wan est `google/umt5-xxl` ; il est téléchargé automatiquement par `transformers` lors du premier appel.

---

## Installation

Placez le fichier `orchestrator.py` et le dossier `wan2_2/` côte à côte dans votre projet :

```
mon_projet/
├── orchestrator.py
└── wan2_2/
    ├── __init__.py
    ├── config.py
    ├── generate.py
    ├── convert.py
    ├── ...
```

Les imports se résolvent de deux manières (relatifs ou absolus), donc le pipeline fonctionne aussi bien lorsque `orchestrator` est importé en tant que module top-level que depuis l'intérieur d'un package.

---

## Utilisation

> Toutes les fonctions présentées ici sont importables depuis `orchestrator`.

### 1. Conversion d'un checkpoint PyTorch vers MLX

Téléchargez un checkpoint officiel Wan (par exemple `Wan2.2-T2V-A14B`) puis convertissez-le :

```python
from orchestrator import run_convert

run_convert(
    checkpoint_dir="./Wan2.2-T2V-A14B",
    output_dir="./Wan2.2-T2V-A14B-MLX",
    dtype="bfloat16",       # "float16", "float32" ou "bfloat16"
    model_version="auto",   # "2.1", "2.2" ou "auto"
)
```

La conversion détecte automatiquement si le checkpoint est mono-modèle ou bi-modèle, et produit un dossier MLX prêt à l'inférence (`model.safetensors` pour mono, ou `low_noise_model.safetensors` + `high_noise_model.safetensors` pour le bi-modèle Wan2.2 14B).

Vous pouvez également quantifier dès la conversion :

```python
run_convert(
    checkpoint_dir="./Wan2.2-T2V-A14B",
    output_dir="./Wan2.2-T2V-A14B-MLX-Q4",
    quantize=True,
    bits=4,           # 4 ou 8
    group_size=64,    # 32, 64 ou 128
)
```

### 2. Quantification (optionnelle)

Si vous avez déjà un modèle MLX converti et que vous souhaitez seulement le quantifier :

```python
from orchestrator import run_quantize

run_quantize(
    checkpoint_dir="./Wan2.2-T2V-A14B-MLX",
    output_dir="./Wan2.2-T2V-A14B-MLX-Q4",
    bits=4,
    group_size=64,
)
```

### 3. Génération texte-vers-vidéo (T2V)

```python
from orchestrator import run_generate

run_generate(
    model_dir="./Wan2.2-T2V-A14B-MLX",
    prompt="un chat surfant sur une vague au coucher du soleil, cinématographique",
    output_path="chat_surf.mp4",
    width=1280,
    height=704,
    num_frames=81,    # doit satisfaire (N-1) % 4 == 0
    seed=42,
)
```

Un raccourci `run_t2v` existe également pour plus de lisibilité :

```python
from orchestrator import run_t2v

run_t2v(
    model_dir="./Wan2.2-T2V-A14B-MLX",
    prompt="un dragon volant au-dessus de montagnes enneigées",
    output_path="dragon.mp4",
)
```

### 4. Génération image-vers-vidéo (I2V)

Passez une image de référence : le pipeline anime cette image en suivant le prompt.

```python
from orchestrator import run_generate

run_generate(
    model_dir="./Wan2.2-I2V-A14B-MLX",
    prompt="l'homme commence à marcher vers l'avant",
    image="./portrait.png",
    output_path="marche.mp4",
)
```

Ou avec le raccourci dédié :

```python
from orchestrator import run_i2v

run_i2v(
    model_dir="./Wan2.2-I2V-A14B-MLX",
    prompt="le chat se met à courir dans l'herbe",
    image="./chat.jpg",
    output_path="chat_court.mp4",
)
```

### 5. Utilisation des LoRAs

Vous pouvez appliquer un ou plusieurs LoRAs sous forme de paires `(chemin, force)`.

LoRAs appliqués à **tous** les transformers :

```python
run_generate(
    model_dir="./Wan2.2-T2V-A14B-MLX",
    prompt="…",
    output_path="out.mp4",
    loras=[
        ("./loras/style_anime.safetensors", 0.8),
        ("./loras/detail_boost.safetensors", 0.5),
    ],
)
```

Sur les modèles bi-modèles (Wan2.2 14B), il est possible de cibler séparément le transformer high-noise et le transformer low-noise :

```python
run_generate(
    model_dir="./Wan2.2-T2V-A14B-MLX",
    prompt="…",
    output_path="out.mp4",
    loras_high=[("./loras/composition.safetensors", 1.0)],
    loras_low=[("./loras/details.safetensors", 0.7)],
)
```

---

## Paramètres avancés de `run_generate`

| Paramètre | Type | Description |
|-----------|------|-------------|
| `prompt` | `str` | Prompt positif. |
| `negative_prompt` | `str` | Prompt négatif. `None` (défaut) utilise le prompt négatif chinois du config ; `""` désactive. |
| `width`, `height` | `int` | Dimensions vidéo en pixels. Doivent être divisibles par `patch × stride` du VAE. |
| `num_frames` | `int` | Nombre de frames. Contrainte : `(N-1) % 4 == 0` (ex. 49, 81, 121…). |
| `steps` | `int` | Nombre de pas de diffusion. `None` ⇒ valeur par défaut du config. |
| `guide_scale` | `float` ou `(low, high)` | Échelle CFG. Tuple pour bi-modèle. |
| `shift` | `float` | Décalage du planificateur de bruit. |
| `seed` | `int` | Seed aléatoire ; `-1` ⇒ aléatoire. |
| `scheduler` | `str` | `"unipc"` (défaut), `"euler"` ou `"dpm++"`. |
| `tiling` | `str` | Mode de découpage du VAE : `"auto"`, `"none"`, `"default"`, `"aggressive"`, `"conservative"`, `"spatial"`, `"temporal"`. |
| `no_compile` | `bool` | Désactive `mx.compile` sur le transformer (utile pour le débogage). |
| `trim_first_frames` | `int` | Nombre de positions latentes temporelles supplémentaires à générer puis supprimer en début de vidéo. Mettre `1` corrige souvent les artefacts de première frame sur les modèles 14B. |
| `debug_latents` | `bool` | Affiche des statistiques par position latente après le débruitage. |

---

## Briques de bas niveau

Si vous avez besoin de composer le pipeline vous-même (par exemple pour batcher des prompts, partager un encodeur entre plusieurs générations, ou intégrer Wan dans un système plus large), `orchestrator` ré-exporte les briques unitaires :

```python
from orchestrator import (
    run_load_wan_model,
    run_load_t5_encoder,
    run_load_vae_decoder,
    run_load_vae_encoder,
    run_encode_text,
    run_save_video,
    run_preprocess_image,
    # Fabriques de config
    run_default_config,
    run_config_t2v_14b,
    run_config_i2v_14b,
    run_config_ti2v_5b,
    run_config_wan21_t2v_14b,
    run_config_wan21_t2v_1_3b,
    # Classes
    WanModel,
    WanModelConfig,
)
```

Exemple : encoder un prompt une seule fois et le réutiliser :

```python
from transformers import AutoTokenizer
from orchestrator import (
    run_config_t2v_14b,
    run_load_t5_encoder,
    run_encode_text,
)

config = run_config_t2v_14b()
tokenizer = AutoTokenizer.from_pretrained("google/umt5-xxl")
encoder = run_load_t5_encoder("./Wan2.2-T2V-A14B-MLX/t5_encoder.safetensors", config)

embedding = run_encode_text(encoder, tokenizer, "un robot dansant la salsa")
# embedding : tenseur (L, 4096) prêt à alimenter le transformer
```

---

## Architecture du pipeline

Le pipeline complet enchaîne les étapes suivantes :

1. **Tokenisation + encodage texte** via le T5 (umT5-XXL) → embedding (L, 4096).
2. **Préparation du conditionnement** :
   - T2V : aucun conditionnement visuel.
   - I2V : encodage de l'image d'entrée par le VAE encoder + masque temporel.
3. **Échantillonnage du bruit latent** initial à la résolution latente cible.
4. **Boucle de diffusion** avec le scheduler choisi (`unipc`, `euler` ou `dpm++`) :
   - Pour les modèles **bi-modèles** : le transformer **high-noise** est utilisé jusqu'à `boundary`, puis le transformer **low-noise** prend le relais.
   - Pour les modèles **mono-modèles** : un seul transformer est utilisé tout au long.
   - À chaque pas, application du CFG avec `guide_scale`.
5. **Décodage VAE** des latents finaux en frames pixels (avec tiling configurable pour économiser la mémoire).
6. **Sauvegarde** du résultat en MP4 via `imageio` (FPS pris du config : 16 par défaut, 24 pour TI2V-5B).

---

## Structure du projet

```
.
├── orchestrator.py              # API publique (fonctions run_*)
└── wan2_2/
    ├── __init__.py
    ├── config.py                # WanModelConfig + presets par variante
    ├── wan_2.py                 # WanModel — le transformer principal
    ├── transformer.py           # Blocs transformer
    ├── attention.py             # Attention + RoPE
    ├── rope.py                  # Rotary Position Embeddings
    ├── text_encoder.py          # T5 (umT5-XXL) encoder
    ├── vae.py                   # VAE Wan2.1 (z=16)
    ├── vae22.py                 # VAE Wan2.2 (z=48, pour TI2V-5B)
    ├── tiling.py                # Découpage VAE (spatial/temporel)
    ├── scheduler.py             # Schedulers UniPC / Euler / DPM++
    ├── generate.py              # Boucle de génération end-to-end
    ├── convert.py               # Conversion PyTorch → MLX + quantification
    ├── i2v_utils.py             # Préprocessing image et masque I2V
    ├── postprocess.py           # Sauvegarde MP4
    ├── utils.py                 # Chargement des poids et utilitaires
    └── lora/                    # Gestion des LoRAs
```

---

Bonne génération !
