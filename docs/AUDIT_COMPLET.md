# Audit Complet & Plan de Finalisation — Tachelhit ASR (ⵜⴰⵛⵍⵃⵉⵜ)

> **Date de l'audit :** 19 décembre 2026  
> **Dépôt GitHub :** `OthmaneW37/tachelhit-asr` (branche `main`, commit `52b59d5`)  
> **Dépôt Hugging Face :** `OthmaneW/tachelhit-asr` (initialisé, aucun poids publié à ce jour)  
> **Matériel cible :** AMD Radeon RX 9060 XT (16 Go VRAM, RDNA4 `gfx1200`) sous WSL2 Ubuntu 24.04 + ROCm 7.2.1  

> **Mise à jour du 19 décembre 2026 :** les jalons 0 à 3 sont faits (hors publication), ainsi que l'outillage du jalon 4, le modèle MMS du jalon 5 et la démo locale du jalon 6. L'état à jour est dans [ROADMAP.md](ROADMAP.md) et les scores dans le [README](../README.md).

Ce document sert de **dossier de référence unique** pour reprendre, corriger, améliorer et mener le projet **Tachelhit ASR** jusqu'à sa publication complète (modèles, premier benchmark ouvert de transcription Tachelhit, démo Hugging Face Spaces et rapport technique).

---

## Table des matières

1. [Évaluation de l'idée initiale : ce que vaut vraiment le projet](#1-évaluation-de-lidée-initiale--ce-que-vaut-vraiment-le-projet)
2. [État des lieux : où en est exactement le projet aujourd'hui ?](#2-état-des-lieux--où-en-est-exactement-le-projet-aujourdhui-)
3. [Audit technique approfondi (Code, Données, ML & Infra)](#3-audit-technique-approfondi-code-données-ml--infra)
   - [3.1 Points forts actuels](#31-points-forts-actuels)
   - [3.2 Failles méthodologiques ML & Données (Critiques)](#32-failles-méthodologiques-ml--données-critiques)
   - [3.3 Bugs logiciels & Goulots d'étranglement identifiés dans le code](#33-bugs-logiciels--goulots-détranglement-identifiés-dans-le-code)
4. [Opportunités stratégiques découvertes pendant l'audit](#4-opportunités-stratégiques-découvertes-pendant-laudit)
5. [Catalogue des améliorations recommandées](#5-catalogue-des-améliorations-recommandées)
6. [Plan d'action complet étape par étape (Feuille de route opérationnelle)](#6-plan-daction-complet-étape-par-étape-feuille-de-route-opérationnelle)
7. [Cible finale du projet ("Definition of Done")](#7-cible-finale-du-projet-definition-of-done)

---

## 1. Évaluation de l'idée initiale : ce que vaut vraiment le projet

### Rappel de la thèse du projet
Le **Tachelhit** (*tašlḥiyt*, ISO 639-3 `shi`, région du Souss au Maroc) est parlé quotidiennement par plusieurs millions de locuteurs, mais reste essentiellement oral. Les seules ressources audio ouvertes existantes associent **de la parole Tachelhit à des traductions en Arabe Standard Moderne (MSA)**, et il n'existe **aucun benchmark ouvert de transcription verbatim** du Tachelhit dans sa propre langue (ni en alphabet Latin IRCAM, ni en Tifinagh).

Le projet adopte donc une stratégie en deux temps sur un unique GPU grand public (RX 9060 XT 16 Go) :
1. **Phase A (Traduction vocale / S2TT `shi → ar`)** : exploiter les ~20 h de données ouvertes existantes (`SoufianeDahimi/Tamazight-ASR-Dataset-v2` + `Ma-OpenHub/Tutlait-v1` filtré sur l'accent `souss`) pour entraîner un système audio Tachelhit → texte Arabe.
2. **Phase B (Transcription native `shi → shi`)** : créer le premier jeu de test/benchmark ouvert de transcription Tachelhit (`tachelhit-asr-bench`) annoté en **alphabet Latin IRCAM**, générer automatiquement le **Néo-Tifinagh** par règles déterministes (`tifinagh.py`), et entraîner un modèle de reconnaissance vocale native.

### Mon avis franc et stratégique

* **Valeur scientifique & impact Open-Source : 9,5 / 10.**  
  Une vérification complète sur l'API Hugging Face confirme ta thèse : à ce jour, **`OthmaneW/tachelhit-asr` est le seul dépôt ASR spécifiquement dédié au Tachelhit (`shi`)**, et aucun dataset de transcription audio Tachelhit (Latin ou Tifinagh) n'existe. Ce n'est pas un projet « jouet » : si la Phase B produit ne serait-ce que **2 à 5 heures proprement annotées et vérifiées**, cela devient instantanément **la référence standard** pour toute la communauté NLP amazighe et un article tout à fait publiable (AfricaNLP, ArabicNLP, LREC, Interspeech Low-Resource).
* **Le choix « Latin IRCAM comme pivot + Tifinagh dérivé par règles » est excellent :**
  1. Beaucoup plus rapide à taper et à relire pour les annotateurs humains.
  2. Évite au décodeur BPE de Whisper de fragmenter chaque lettre Tifinagh en 2 ou 3 octets UTF-8 rares (ce qui gaspille la fenêtre de 448 tokens et ralentit l'inférence).
  3. Permet d'offrir les **deux écritures** gratuitement à l'utilisateur final sans doubler les données d'entraînement.
* **La nuance technique essentielle à garder en tête sur la Phase A :**  
  La Phase A n'est **pas** de la reconnaissance vocale (ASR) au sens strict, mais de la **traduction vocale directe de bout en bout (*End-to-End Speech-to-Text Translation*, S2TT `shi → ar`)** sans transcription intermédiaire.
  * Pour `whisper-small`, c'est une tâche **très difficile** : son encodeur audio n'a quasiment jamais entendu de Tachelhit pendant son pré-entraînement, et sa tâche `translate` native n'a été entraînée que vers l'anglais (`X → en`). En forçant `<|ar|><|transcribe|>`, on oblige l'attention croisée à traduire à la volée des phonèmes amazighs en mots arabes standards.
  * **Preuve empirique sur Hugging Face :** un modèle tiers récent (`ibrahym28/whisper-small-tamazight-to-arabic`), fine-tuné 1 000 steps sans nettoyage particulier, plafonne à **BLEU = 1,24** (loss = 2,03).
  * **Conséquence :** en Phase A, le **WER sera naturellement élevé** (car une même phrase Tachelhit admet plusieurs traductions arabes valides). C'est le **chrF** et le **BLEU** qui doivent piloter l'évaluation, et il faudra **régulariser fortement** et tester un backbone plus costaud comme **`whisper-large-v3-turbo`** (qui tient facilement dans tes 16 Go de VRAM !).

---

## 2. État des lieux : où en est exactement le projet aujourd'hui ?

L'historique Git montre que tout le socle a été construit les **28 et 29 octobre 2026** (5 commits), et que le projet s'est arrêté **juste au moment de lancer l'entraînement complet de la Phase A** après avoir résolu deux blocages sous WSL (blocage du multiprocessing `datasets.map` et dépassement mémoire GPU à `batch_size=16`).

### Synthèse d'avancement par composant

| Brique du projet | Statut | Avancement | Détails de ce qui existe / ce qui manque |
| :--- | :---: | :---: | :--- |
| **Squelette Python & Packaging** | ✅ Fait | **90 %** | `pyproject.toml` propre (`hatchling`), modules clairs dans `src/tachelhit_asr/`. Manque juste un module d'inférence CLI et `pythonpath = ["src"]` pour pytest. |
| **Infra GPU AMD ROCm / WSL2** | ✅ Validé | **100 %** | `scripts/setup_wsl_rocm.sh` + `docs/SETUP_ROCM.md` (ROCm 7.2.1, `librocdxg` 1.2.2, PyTorch 2.9.1+rocm7.2.1 sur RX 9060 XT `gfx1200`). Smoke test validé sur GPU. |
| **Chargement des données (`data.py`)** | ⚠️ Partiel | **65 %** | Charge `dahimi` et `tutlait_souss` en 16 kHz via `soundfile` + `soxr`. Mais **aucun split de validation propre**, aucun filtrage du bruit/désalignement, pas de shuffle avant `max_samples`. |
| **Pipeline d'entraînement (`train.py`)** | ⚠️ À corriger | **70 %** | Fonctionnel sur le smoke test, mais pré-calcule ~20,5 Go de Mel-spectrogrammes sur disque, sélectionne le meilleur checkpoint sur le `test` set, et manque de régularisation (SpecAugment/Dropout/EarlyStopping). |
| **Évaluation & Métriques (`evaluate.py`, `metrics.py`)** | ⚠️ Partiel | **75 %** | Calcule WER, CER, chrF + export JSONL. Manque BLEU, garde-fous anti-répétition à la génération, `attention_mask`, et le support de modèles CTC (Meta MMS). |
| **Normalisation & Tifinagh (`text.py`, `tifinagh.py`)** | ⚠️ Bugs | **70 %** | Translittération de base fonctionnelle (6 tests unitaires), mais **incompatible avec les balises de `TRANSCRIPTION_GUIDE.md`** (`[noise]`, `[fr:...]`, `[?]`) et avec l'Unicode décomposé (NFD). |
| **Exécution Phase A (`shi → ar`)** | ❌ Non finalisé | **10 %** | Script `scripts/run_phase_a.sh` prêt, mais **aucun score baseline ni modèle entraîné** n'est publié dans `README.md` ou sur Hugging Face (`OthmaneW/tachelhit-asr` est vide). |
| **Phase B : Benchmark `tachelhit-asr-bench`** | ❌ À faire | **10 %** | `docs/TRANSCRIPTION_GUIDE.md` rédigé, mais 0 minute transcrite/publiée et pas d'outil d'annotation assistée. |
| **Phase B : Modèles Transcription (`shi → shi`)** | ❌ À faire | **0 %** | Pas de script d'évaluation/fine-tuning pour `facebook/mms-1b-all` (`shi`), ni de config Whisper Phase B. |
| **Démo Gradio, Inférence & Rapport** | ❌ À faire | **0 %** | `gradio>=5` est déclaré dans `pyproject.toml`, mais aucun `app.py` ni rapport technique n'existe encore. |

---

## 3. Audit technique approfondi (Code, Données, ML & Infra)

### 3.1 Points forts actuels
1. **Clarté et sobriété exemplaires du code :** ~770 lignes au total, aucune abstraction inutile, configuration pilotée par YAML directement injectée dans `Seq2SeqTrainingArguments`.
2. **Contournement malin de FFmpeg / `torchcodec` (`src/tachelhit_asr/data.py:29-38`) :** `Audio(decode=False)` suivi de `soundfile` + `soxr` sur les octets bruts évite 90 % des crashs d'environnement audio sous Windows et WSL.
3. **Documentation ROCm RDNA4 de grande qualité (`scripts/setup_wsl_rocm.sh`, `docs/SETUP_ROCM.md`) :** l'intégration de `librocdxg` pour ROCm 7.2.1 sous WSL2 Ubuntu 24.04 est propre, idempotente et reproductible.
4. **Choix de `chrF` pour `metric_for_best_model` :** beaucoup plus pertinent et stable que le WER pour évaluer une sortie en arabe morphologiquement riche.

---

### 3.2 Failles méthodologiques ML & Données (Critiques)

L'inspection directe des métadonnées et statistiques réelles des deux datasets sur Hugging Face a mis en évidence **4 problèmes majeurs** qu'il faut absolument corriger avant de lancer les entraînements longs :

#### 🔴 Critique 1 — Fuite du jeu de test (*Test Set Leakage*) dans la sélection du modèle
* **Où :** `configs/whisper-small-shi2ar.yaml:9-11` (`eval_split: test`, `max_eval_samples: 500`, `load_best_model_at_end: true`) + `scripts/run_phase_a.sh:21-22`.
* **Problème :** Le modèle évalue ses checkpoints tous les 500 steps **directement sur le split `test`** pour choisir le meilleur checkpoint, puis `run_phase_a.sh` rapporte le score final sur **exactement ces 500 mêmes exemples** (`ds.select(range(500))`). C'est une fuite de validation/test classique qui invaliderait les résultats dans un rapport technique.
* **Réalité des splits sur Hugging Face :**
  * `Ma-OpenHub/Tutlait-v1` possède **3 splits** : `train` (dont **3 015** `souss`), `validation` (662 exemples tous accents confondus, à filtrer sur `souss`), et `test` (dont seulement **150** `souss`).
  * `SoufianeDahimi/Tamazight-ASR-Dataset-v2` ne possède que **2 splits** : `train` (**18 309** exemples) et `test` (**2 035** exemples).
* **Correction à appliquer :** Créer un split `validation` propre en prélevant ~5 à 10 % de `dahimi/train` (groupé par vidéo source, voir point suivant !) + `tutlait_souss/validation`, et **ne jamais toucher à `test`** pendant l'entraînement.

#### 🔴 Critique 2 — Fuite locuteurs/films entre `train` et `test` dans `dahimi`
* **Ce que révèlent les données réelles de `dahimi` :** Chaque exemple contient un champ `metadata` (`{"duration": 3.75, "language": "tam", "source": "video22", "start_time": 1156.25, "end_time": 1160.0}`). Or les **mêmes vidéos** (ex. `video22`, épisodes de la série *Baba Ali*) apparaissent à la fois dans `train` et dans `test` !
* **Impact :** Le split officiel de `dahimi` est un découpage aléatoire par réplique, pas par film/locuteur. Le modèle entend donc les mêmes acteurs, la même musique de fond et les mêmes noms propres (*Baba Ali, Ruqayya, Bel3id*) à l'entraînement et au test.
* **Correction à appliquer :**
  1. Conserver le `test` officiel de `dahimi` pour pouvoir se comparer aux autres travaux publics, **mais** documenter explicitement cette limite.
  2. Construire notre split `validation` de `dahimi` en isolant **des vidéos entières** (`metadata["source"]` disjoints du `train`) pour mesurer la vraie généralisation inter-films.
  3. Toujours rapporter les scores **séparément** sur `dahimi` (films/séries) et sur `tutlait_souss` (crowdsourcé, 38 locuteurs distincts en test), jamais uniquement une moyenne globale.

#### 🟠 Critique 3 — Bruit massif de sous-titrage dans `dahimi` et clips non vérifiés dans `tutlait`
* **Ce que révèlent les exemples réels :**
  * Dans `dahimi`, **3 209 clips sur 11 190** durent entre **0,37 s et 1,68 s**. Par exemple, l'échantillon `test[1]` dure **0,625 seconde** mais son texte arabe fait **9 mots** (*« أتمنى أن يكون سبب شفائها، جازاك الله خير »*) — physiquement impossible à prononcer en 0,6 s (sous-titre de film décalé ou coupé). D'autres répliques sont tronquées par `...` ou manquent d'espaces après la virgule arabe (`أحسنت،نساء`).
  * Dans `tutlait-v1`, **87 % du `train`** (10 549 / 12 116) et **100 % du `test`** ont `verified = False`, et certains enregistrements montent jusqu'à **120,25 secondes**.
* **Correction à appliquer :** Ajouter un filtre d'hygiène des données avant l'entraînement :
  * Rejeter les textes vides après normalisation (`len(normalize_arabic(text)) == 0`).
  * Rejeter les audios trop courts (`duration < 0.6s`).
  * Rejeter les sous-titres manifestement désalignés via le débit de caractères (`len(norm_text) / duration > 35` caractères/seconde ou `< 1.0` car./s sur des clips longs).
  * Nettoyer les artefacts typographiques de sous-titres (`...`, balises `[موسيقى]`, ponctuation collée aux mots).

#### 🟠 Critique 4 — Risque élevé de sur-apprentissage (*Overfitting*) dans `whisper-small-shi2ar.yaml`
* **Calcul exact :** `18 309 (dahimi) + 3 015 (tutlait_souss) = 21 324` exemples d'entraînement. Avec un batch effectif de `8 × 4 = 32`, **1 époque ≈ 666 steps**. Configurer `max_steps: 5000` revient à entraîner pendant **~7,5 époques**.
* **Problème :** Dans `transformers`, `openai/whisper-small` a par défaut **`dropout = 0.0`** et **`apply_spec_augment = False`**, et le fichier YAML n'active ni `weight_decay`, ni `label_smoothing_factor`, ni `EarlyStoppingCallback`. Sur ~20 h de données bruyantes, Whisper sur-apprend dès **1 500 à 2 000 steps (2–3 époques)** et se met à halluciner en boucles de répétition à l'inférence.
* **Correction à appliquer :**
  * Activer `apply_spec_augment = True` (`mask_time_prob = 0.05`, `mask_feature_prob = 0.05`) et `dropout = 0.1` sur le modèle.
  * Ajouter `weight_decay: 0.01`, `label_smoothing_factor: 0.1` (très efficace en traduction vocale où plusieurs formulations arabes sont justes), `max_steps: 3000` (~4,5 époques) et `EarlyStoppingCallback(early_stopping_patience=3)`.

---

### 3.3 Bugs logiciels & Goulots d'étranglement identifiés dans le code

| # | Fichier & Lignes | Sévérité | Description précise du problème | Solution recommandée |
| :-: | :--- | :---: | :--- | :--- |
| **B1** | `src/tachelhit_asr/train.py:45-58` | 🔴 Haute | **Explosion disque (~20,5 Go) & lenteur (~15 min) :** `ds.map(prepare)` matérialise sur disque `input_features` de taille fixe `(80, 3000)` en float32 (**960 Ko par clip**, même si l'audio dure 2,5 s !) pour les 21 324 clips, **avant même** de filtrer les durées `> 30s`. | Filtrer d'abord sur métadonnées/texte, garder l'audio compressé en mémoire/Arrow (~1,5 Go), et calculer `feature_extractor` **à la volée** via `ds.with_transform(...)` ou dans `SpeechSeq2SeqCollator` avec `dataloader_num_workers: 4`. Préparation ramenée de **15 min → < 5 s** et **0 Go disque**. |
| **B2** | `src/tachelhit_asr/text.py:22-27` & `docs/TRANSCRIPTION_GUIDE.md:36-41` | 🔴 Haute | **Incompatibilité entre le guide d'annotation et la normalisation :** Le guide prescrit `[fr:telefon]`, `[noise]`, `[?]` et `*tagant`. Or `normalize_latin_transcript` remplace la ponctuation par des espaces : `[fr:telefon]` devient `"fr telefon"` (faux mot `"fr"` compté dans le WER !) et `[noise]` devient le mot `"noise"` ! | Traiter explicitement les balises avant `_PUNCT.sub` : supprimer `[noise]` / `[music]` / `[?]`, remplacer `\[(?:fr|ar):([^\]]+)\]` par `\1` (garder le mot prononcé sans le préfixe de langue), supprimer `*`, et harmoniser `ε→ɛ`, `γ→ɣ`. |
| **B3** | `src/tachelhit_asr/tifinagh.py:22-43` | 🟠 Moyenne | **Double bug de translittération Tifinagh :** (1) Absence de `unicodedata.normalize("NFC", text)` : un `ḍ` tapé en Unicode décomposé NFD (`d` + point souscrit `U+0323`) devient `ⴷ̣` au lieu de `ⴹ`. (2) Les balises `[noise]` ou `[fr:telefon]` sont translittérées littéralement en `[ⵏⵓⵉⵙⴻ]` et `[ⴼⵔ:ⵜⴻⵍⴻⴼⵓⵏ]`. | Appliquer `unicodedata.normalize("NFC", text)` en entrée de `normalize_latin()`, et ignorer/nettoyer les balises entre crochets `[...]` lors de la conversion en Tifinagh. |
| **B4** | `src/tachelhit_asr/data.py:47-48` | 🟠 Moyenne | **Biais sur `--max-samples` :** `ds.select(range(min(max_samples, len(ds))))` sélectionne les `N` premières lignes sans mélange préalable. Si le dataset est trié par vidéo ou par locuteur, l'évaluation partielle est biaisée. | Appliquer `ds = ds.shuffle(seed=42)` avant `ds.select(...)` lorsqu'un sous-échantillonnage `max_samples` est demandé (ou stratifier). |
| **B5** | `src/tachelhit_asr/train.py:83-105` | 🟡 Moyenne | **Métrique d'évaluation agrégée opaque pendant l'entraînement :** `load_mixture(["dahimi", "tutlait_souss"])` fusionne les deux sources en un seul dataset d'évaluation (dominé à ~77 % par `dahimi`). | Passer un dictionnaire `eval_dataset={"val_dahimi": ..., "val_tutlait": ...}` à `Seq2SeqTrainer` pour suivre les deux courbes séparément. |
| **B6** | `src/tachelhit_asr/evaluate.py:34,44-50` | 🟡 Moyenne | **Inférence fragile :** (1) `torch_dtype` est déprécié dans `transformers>=4.57` (utiliser `dtype`). (2) Pas de `return_attention_mask=True` passé à `model.generate()`. (3) Aucun paramètre anti-boucle d'hallucination (`no_repeat_ngram_size=4` ou `repetition_penalty=1.1`). (4) Troncature silencieuse à 30 s si un clip dépasse 30 s. | Passer `attention_mask`, ajouter une option de pénalité de répétition / beam search léger, filtrer ou découper en chunks les clips `> 30 s`, et ajouter le calcul du **BLEU** (`sacrebleu.corpus_bleu`) à côté de WER/CER/chrF. |
| **B7** | `pyproject.toml:38-39` & `scripts/run_phase_a.sh:10` | 🟢 Basse | **Ergonomie dev (DX) :** `pytest` échoue si le package n'est pas installé en mode `-e` faute de `pythonpath = ["src"]`. Dans `run_phase_a.sh`, le chemin `/mnt/c/Users/othma/...` est codé en dur. | Ajouter `pythonpath = ["src"]` dans `[tool.pytest.ini_options]` et rendre `HF_HUB_CACHE` générique ou auto-détecté dans `run_phase_a.sh`. |

---

## 4. Opportunités stratégiques découvertes pendant l'audit

En interrogeant l'écosystème Hugging Face actuel pendant cet audit, **4 leviers majeurs** ressortent pour démultiplier la qualité du projet avec ton matériel actuel (RX 9060 XT 16 Go) :

### 🚀 Levier 1 — Meta MMS (`facebook/mms-1b-all`) possède DÉJÀ un adaptateur Tachelhit (`shi`) !
C'est la découverte la plus importante pour la **Phase B** :
* Le modèle `facebook/mms-1b-all` de Meta inclut **déjà** le code langue **`shi` (Tachelhit)** en reconnaissance vocale CTC (ainsi que `facebook/mms-tts-shi` en synthèse vocale !).
* **Attention au piège orthographique découvert dans `vocab.json` de MMS :** l'adaptateur `shi` de MMS utilise une orthographe latine de type biblique :
  `a b d e f g h i j k l m n q r s t u w y z â ÿ ġ š ε ḍ ḥ ḫ ṣ ṭ ẓ`
  alors que ton projet utilise l'orthographe **Latin IRCAM** (`ɣ` au lieu de `ġ`, `c` au lieu de `š`, `ɛ` au lieu de `ε`, `x` au lieu de `ḫ`).
* **Double gain immédiat :**
  1. **Baseline Zero-Shot Phase B prête à l'emploi** (à condition d'ajouter une table de correspondance `ġ→ɣ, š→c, ε→ɛ, ḫ→x` avant le calcul du CER/WER pour une comparaison équitable !).
  2. **Pré-annotation automatique pour créer `tachelhit-asr-bench` 3× à 5× plus vite :** au lieu de transcrire 2 à 5 h d'audio à partir d'une page blanche (~40 h de travail humain), tu fais tourner `mms-1b-all (shi)` + conversion vers IRCAM pour générer un brouillon de transcription sur chaque clip, et l'annotateur humain n'a plus qu'à écouter et corriger !

### 🚀 Levier 2 — `openai/whisper-large-v3-turbo` (809 M) sur la RX 9060 XT (16 Go)
* Dans `docs/SETUP_ROCM.md`, seuls `whisper-small` (244 M), `whisper-medium` (769 M) et `whisper-large-v3` (1,55 B) sont envisagés.
* Or **`openai/whisper-large-v3-turbo`** (809 M paramètres) combine **l'encodeur audio complet de 32 couches de `large-v3`** (entraîné sur 5 millions d'heures, beaucoup plus riche acoustiquement que `small`) avec un **décodeur allégé à 4 couches**.
* Résultat : en `bf16` avec `gradient_checkpointing` (ou LoRA), il **tient aisément dans 16 Go de VRAM**, s'entraîne et génère **plus vite que `whisper-medium`**, et donne des résultats nettement supérieurs en régime *low-resource*.

### 🚀 Levier 3 — `facebook/seamless-m4t-v2-large` (ou `medium`) comme référence S2TT
* Contrairement à Whisper (qui n'a jamais appris à traduire vers l'arabe pendant son pré-entraînement), **SeamlessM4T-v2** est nativement un modèle de **traduction vocale multilingue vers l'Arabe (`tgt_lang="arb"`)**. L'inclure en baseline zero-shot (ou fine-tuning LoRA) en Phase A donnera une crédibilité scientifique énorme à ton tableau comparatif.

### 🚀 Levier 4 — Jeux de données & modèles tiers utiles pour validation croisée
* **Modèle concurrent à battre en Phase A :** `ibrahym28/whisper-small-tamazight-to-arabic` (public sur HF). L'évaluer avec exactement ton script `evaluate.py` sur `dahimi` et `tutlait_souss` fournira un point de comparaison externe objectif.
* **Validation massive de `tifinagh.py` :** Le dataset `abdelhaqueidali/Tashelhit-Tifinagh-Latin-Parallel-Tatoeba-Dataset` sur Hugging Face contient des paires parallèles Tachelhit Latin ↔ Tifinagh qui permettront de tester `latin_to_tifinagh` sur des centaines de vraies phrases et de repérer tous les cas limites orthographiques.

---

## 5. Catalogue des améliorations recommandées

### A. Améliorations Court Terme (Avant de lancer l'entraînement Phase A)
1. **Zéro-stockage Mel (`on-the-fly feature extraction`)** dans `train.py` pour supprimer les 20,5 Go d'écriture disque et les 15 minutes d'attente sous WSL.
2. **Création d'un split `validation` sans fuite** : `tutlait_souss[validation]` + 10 % des vidéos (`metadata.source`) de `dahimi[train]`.
3. **Filtrage qualité automatique des données** : durée $\in [0.6\text{ s}, 30.0\text{ s}]$, texte non vide, ratio `caractères / seconde` réaliste, nettoyage des `...` de sous-titres.
4. **Régularisation complète de Whisper** : `SpecAugment` (`apply_spec_augment=True`), `dropout=0.1`, `weight_decay=0.01`, `label_smoothing_factor=0.1`, `EarlyStoppingCallback`.
5. **Enrichissement des métriques** : ajouter **BLEU** (`sacrebleu.corpus_bleu`) aux côtés de `chrF`, `CER` et `WER`, plus le taux d'hallucinations (ratio de longueur `len(pred)/len(ref)`).
6. **Correction de `text.py` et `tifinagh.py`** : normalisation Unicode `NFC`, gestion propre de `[fr:...]`, `[ar:...]`, `[noise]`, `[?]`, `*mot`, et normaliseur orthographique MMS → IRCAM.

### B. Améliorations Moyen Terme (Pour réussir la Phase B sans s'épuiser)
1. **Support de Meta MMS (`Wav2Vec2ForCTC`) dans le repo** (`src/tachelhit_asr/mms.py` ou intégration dans `evaluate.py` / `train.py` pour le fine-tuning d'adaptateurs CTC sur 2 à 5 h de données — MMS-1B avec adaptateurs est réputé **bien meilleur que Whisper** quand on n'a que 2 à 5 heures d'audio transcrit !).
2. **Mini-outil local d'annotation assistée (Gradio ou Label Studio)** : charge les clips audio, affiche la pré-transcription générée par `mms-1b-all (shi)` convertie en Latin IRCAM + l'aperçu Tifinagh en direct, permet de corriger en 10 secondes par clip et sauvegarde en JSONL/Parquet avec `annotator_id`, `quality_flag` et `speaker_region`.
3. **Stratégie de sourcing audio propre pour `tachelhit-asr-bench` (2 à 5 h)** :
   * **Sous-ensemble Test (Priorité n°1 — 1,5 h à 2 h, ~1 000 clips) :**
     * Re-transcrire en Tachelhit Latin IRCAM les **150 clips `test`** + les clips `validation` de `tutlait_souss` (licence **CC-BY-4.0**, locuteurs variés, déjà découpés, avec la traduction arabe existante qui crée automatiquement un **benchmark triple : Audio Tachelhit + Transcription Tachelhit + Traduction Arabe** !).
     * Compléter avec **1 h d'enregistrements originaux consentis** (3 à 6 locuteurs natifs variés : hommes/femmes, sous-régions Agadir / Tiznit / Taroudant / Tafraout, parole spontanée + lecture) sous licence CC-BY-4.0.
   * **Sous-ensemble Train/Dev Phase B (2 h à 3 h supplémentaires) :** sélection des meilleurs clips vérifiés de `tutlait_souss[train]` (`verified == True` en priorité !).

### C. Améliorations Produit & Recherche (Pour la finition et la visibilité)
1. **Modèle Multi-tâche unifié (Whisper)** : une fois que tu possèdes des paires `(Audio Tachelhit → Transcription Latin IRCAM)` ET `(Audio Tachelhit → Traduction Arabe)` sur les mêmes clips `tutlait_souss`, tu peux fine-tuner un seul `whisper-large-v3-turbo` capable de :
   * **Transcrire en Tachelhit** (et afficher Latin IRCAM + Tifinagh `ⵜⴰⵛⵍⵃⵉⵜ`),
   * **Traduire directement en Arabe** !
2. **Export `faster-whisper` (CTranslate2 INT8/FP16)** : permet de faire tourner la démo sur un **Hugging Face Space CPU gratuit** avec une latence de ~1 à 2 secondes par phrase (au lieu de 15–20 s avec PyTorch CPU).
3. **CLI & API Python simple** : une commande `tachelhit-asr transcribe mon_audio.wav --script tifinagh` et `tachelhit-asr translate mon_audio.wav` utilisable en une ligne après `pip install tachelhit-asr`.

---

## 6. Plan d'action complet étape par étape (Feuille de route opérationnelle)

Voici l'ordre exact dans lequel travailler pour avancer sans jamais refaire deux fois le même travail.

```mermaid
flowchart TD
    J0["Jalon 0 : Correctifs Code, Splits sans fuite & Mel à la volée"] --> J1["Jalon 1 : Audit & Filtrage qualité des datasets Phase A"]
    J1 --> J2["Jalon 2 : Baselines Zero-Shot & Modèle tiers (Test set figé)"]
    J2 --> J3["Jalon 3 : Fine-tuning Phase A (Whisper-small & Large-v3-turbo) + Publication v0.1"]
    J3 --> J4["Jalon 4 : Création de tachelhit-asr-bench (Pré-annotation MMS-1B + Revue humaine)"]
    J4 --> J5["Jalon 5 : Modèles de Transcription Phase B (MMS-1B CTC & Whisper Multi-tâche)"]
    J5 --> J6["Jalon 6 : Export faster-whisper, Démo Gradio HF Spaces & Rapport Technique"]
```

---

### 🛠️ Jalon 0 — Assainissement du code, des tests et des splits (1 à 2 jours)

**Objectif :** Corriger tous les bugs identifiés à la section 3 avant de consommer du temps GPU.

- [ ] **0.1 Corriger `src/tachelhit_asr/tifinagh.py` et `src/tachelhit_asr/text.py` :**
  - [ ] Ajouter `unicodedata.normalize("NFC", ...)` dans `tifinagh.normalize_latin`.
  - [ ] Gérer proprement les conventions de `docs/TRANSCRIPTION_GUIDE.md` : `[noise]`, `[?]`, `[fr:mot]`, `[ar:mot]`, `*mot` à la fois dans `normalize_latin_transcript` et dans `latin_to_tifinagh`.
  - [ ] Ajouter un normaliseur / convertisseur `mms_to_ircam` (`ġ→ɣ, š→c, ε→ɛ, ḫ→x, γ→ɣ`) pour évaluer équitablement Meta MMS (`shi`).
- [ ] **0.2 Refactorer `src/tachelhit_asr/data.py` pour éliminer toute fuite de données :**
  - [ ] Conserver la colonne `metadata.source` (pour `dahimi`) et `verified` / `speaker_id` (pour `tutlait_souss`) lors du chargement initial.
  - [ ] Créer un découpage `val` déterministe pour `dahimi` en réservant ~8 % des identifiants `metadata.source` (vidéos entières disjointes de `train`), et utiliser le vrai split `validation` pour `tutlait_souss`.
  - [ ] Ajouter `shuffle(seed=42)` avant `select(range(max_samples))` quand `max_samples` est utilisé.
- [ ] **0.3 Optimiser `src/tachelhit_asr/train.py` (Zéro-disque + Régularisation + Multi-eval) :**
  - [ ] Remplacer le `ds.map(prepare)` lourd (20,5 Go disque) par un filtrage léger suivi d'une extraction Mel **à la volée** dans `SpeechSeq2SeqCollator` (ou `with_transform`).
  - [ ] Permettre de configurer dans le YAML : `apply_spec_augment: true`, `dropout: 0.1`, `early_stopping_patience: 3`.
  - [ ] Évaluer chaque source de `eval_sources` séparément (`eval_dahimi_chrf`, `eval_tutlait_souss_chrf`) et logger la moyenne ou le score cible.
- [ ] **0.4 Améliorer `src/tachelhit_asr/metrics.py` et `src/tachelhit_asr/evaluate.py` :**
  - [ ] Ajouter `bleu` (`sacrebleu.corpus_bleu`) dans `score()`.
  - [ ] Dans `evaluate.py` : remplacer `torch_dtype` par `dtype`, passer `attention_mask`, ajouter `--no-repeat-ngram-size` / `--num-beams`, et sauvegarder la durée et l'identifiant de chaque exemple dans `*_predictions.jsonl` pour faciliter l'analyse d'erreurs.
- [ ] **0.5 Consolider l'outillage (`pyproject.toml` & `tests/`) :**
  - [ ] Ajouter `pythonpath = ["src"]` sous `[tool.pytest.ini_options]`.
  - [ ] Écrire des tests unitaires couvrant : Unicode NFD→NFC en Tifinagh, balises `[fr:telefon]` / `[noise]` / `[?]` / `*tagant`, mapping MMS→IRCAM, et validation sur un échantillon de `Tashelhit-Tifinagh-Latin-Parallel-Tatoeba-Dataset`.
  - [ ] Vérifier `ruff check .` et `pytest`.

**Critère de validation du Jalon 0 :** `pytest` passe à 100 %, `smoke-test.yaml` tourne en quelques secondes sans écrire de gros cache Arrow, et `test` n'est plus jamais appelé pendant `train.py`.

---

### 🧹 Jalon 1 — Audit qualité & Filtrage des données Phase A (0,5 à 1 jour)

**Objectif :** Nettoyer le bruit des sous-titres de films avant l'entraînement.

- [ ] **1.1 Créer un petit script `scripts/inspect_data.py` :**
  - [ ] Calculer par split (`train`, `val`, `test`) et par source (`dahimi`, `tutlait_souss`) : nombre d'exemples, heures d'audio totales, distribution des durées, distribution du ratio `caractères arabes / seconde`, taux de textes vides ou contenant `...`.
- [ ] **1.2 Activer les filtres d'hygiène sur le `train` (uniquement sur `train`, jamais modifier `test` !) :**
  - [ ] `0.6 <= duration <= 30.0` secondes.
  - [ ] Texte normalisé non vide (`len(norm_text) >= 2`).
  - [ ] Ratio `caractères / seconde` compris entre `1.0` et `35.0` (élimine les sous-titres de 10 mots collés sur 0,5 s d'audio ou les silences musicaux de 25 s avec un seul mot).
  - [ ] Nettoyage léger des textes cibles d'entraînement : normaliser les espaces autour de la ponctuation arabe (`،`, `؟`) et retirer les `...` orphelins de fin de sous-titre.

**Critère de validation du Jalon 1 :** Rapport statistique propre affichant le volume exact retenu (attendu : ~17–19 h propres) et 20 échantillons aléatoires inspectés visuellement/auditivement.

---

### 📊 Jalon 2 — Baselines Zero-Shot & Modèle Externe Phase A (0,5 jour GPU)

**Objectif :** Remplir les premières lignes du tableau de résultats sur l'ensemble `test` complet (`dahimi` : 2 035 clips, `tutlait_souss` : 150 clips).

- [ ] **2.1 Évaluer les modèles Zero-Shot et tiers existants :**
  - [ ] `openai/whisper-small` (zero-shot, `language=arabic, task=transcribe`)
  - [ ] `openai/whisper-large-v3-turbo` (zero-shot, `language=arabic, task=transcribe`)
  - [ ] `ibrahym28/whisper-small-tamazight-to-arabic` (baseline fine-tunée publique existante sur HF)
  - [ ] *(Optionnel mais très valorisant)* `facebook/seamless-m4t-v2-large` (zero-shot S2TT vers `arb`)
- [ ] **2.2 Archiver tous les `metrics.json` et `*_predictions.jsonl`** dans un dossier versionné léger `results/phase_a/` (les fichiers `metrics.json` ne pèsent que quelques Ko et méritent d'être versionnés dans Git !).

**Critère de validation du Jalon 2 :** Tableau complet des baselines `WER / CER / chrF / BLEU` sur `dahimi` et `tutlait_souss`.

---

### 🔥 Jalon 3 — Entraînement Phase A (`shi → ar`), Analyse d'erreurs & Publication v0.1 (1 à 2 jours GPU)

**Objectif :** Produire le meilleur modèle ouvert de traduction vocale Tachelhit → Arabe sur ta RX 9060 XT 16 Go.

- [ ] **3.1 Run 1 — `whisper-small` régularisé (`configs/whisper-small-shi2ar.yaml`) :**
  - [ ] `learning_rate: 1e-5`, `warmup_steps: 300`, `max_steps: 3000`, `batch: 8 x 4 = 32`, `bf16: true`, `apply_spec_augment: true`, `dropout: 0.1`, `weight_decay: 0.01`, `label_smoothing_factor: 0.1`, sélection sur `validation` (`chrf`).
- [ ] **3.2 Run 2 — `whisper-large-v3-turbo` (`configs/whisper-large-v3-turbo-shi2ar.yaml`) :**
  - [ ] Tester en full fine-tuning `bf16` + `gradient_checkpointing` (`batch: 4 x 8 = 32`, `lr: 5e-6`) ou LoRA (`peft`, `r=32, alpha=64` sur encodeur + décodeur si besoin de marge VRAM).
- [ ] **3.3 Ablation rapide & Analyse qualitative d'erreurs :**
  - [ ] Tirer 50 prédictions sur `tutlait_souss[test]` et `dahimi[test]` (les 15 meilleures, 15 médianes, 20 pires en `chrF`).
  - [ ] Catégoriser les erreurs avec un locuteur natif : (1) paraphrase arabe valide pénalisée par le WER, (2) faux sens / hallucination lexicale, (3) noms propres amazighs/lieux, (4) emprunts français/darija, (5) bruit / musique de film.
- [ ] **3.4 Publication du jalon Phase A :**
  - [ ] Mettre à jour le tableau `Results` dans `README.md` et `hf/README.md`.
  - [ ] Pousser les poids du meilleur modèle + `processor` + `generation_config.json` + carte de modèle complète sur `huggingface.co/OthmaneW/tachelhit-asr` (ou `OthmaneW/whisper-tachelhit-to-arabic`).

**Critère de validation du Jalon 3 :** Modèle Phase A téléchargeable et utilisable en 3 lignes via `pipeline("automatic-speech-recognition", model="OthmaneW/tachelhit-asr")`, battant nettement les baselines zero-shot et `ibrahym28/whisper-small-tamazight-to-arabic`.

---

### ✍️ Jalon 4 — Construction du Benchmark Phase B `tachelhit-asr-bench` (1 à 2 semaines)

**Objectif :** Créer et publier le **premier benchmark ouvert de transcription Tachelhit** (Latin IRCAM + Néo-Tifinagh).

- [ ] **4.1 Construire le pipeline de pré-annotation assistée par Meta MMS :**
  - [ ] Écrire `scripts/preannotate_mms.py` utilisant `facebook/mms-1b-all` (adaptateur `shi`) + conversion orthographique automatique vers Latin IRCAM.
  - [ ] Créer une petite interface locale `scripts/annotate_app.py` (en Gradio, ~120 lignes) : lecteur audio + raccourci clavier replay + champ texte pré-rempli en Latin IRCAM + prévisualisation Tifinagh en temps réel via `latin_to_tifinagh` + traduction arabe de référence affichée pour aider au contexte + boutons `Valider`, `Incertain (*)`, `Rejeter (bruit)`.
- [ ] **4.2 Constituer et annoter le Test Set en priorité (`tachelhit-asr-bench` v1 — cible : 1,5 h à 2 h, ~800–1 000 clips) :**
  - [ ] **Lot 1 (~25 min, 150 clips) :** Annoter l'intégralité de `tutlait_souss[test]` (licence CC-BY-4.0 → fournit immédiatement un jeu de test **parallèle Audio + Tachelhit Latin + Tachelhit Tifinagh + Arabe** !).
  - [ ] **Lot 2 (~30–45 min) :** Annoter `tutlait_souss[validation]` + un sous-ensemble `verified=True` de locuteurs disjoints.
  - [ ] **Lot 3 (~45–60 min) :** Collecter des enregistrements originaux consentis (CC-BY-4.0) auprès de 4 à 6 locuteurs variés (genres, âges, sous-dialectes du Souss : Agadir, Tiznit, Taroudant, Anti-Atlas) pour garantir un test set 100 % propre et indépendant.
- [ ] **4.3 Contrôle qualité scientifique (Inter-Annotator Agreement) :**
  - [ ] Faire ré-annoter **10 % des clips** (ex. 80–100 clips) à l'aveugle par un second locuteur Tachelhit initié au guide `docs/TRANSCRIPTION_GUIDE.md`.
  - [ ] Calculer le **CER et WER inter-annotateurs** (objectif : CER < 8–10 %) et documenter les conventions tranchées (clitiques, schwa `e`, gémination, labialisation `gʷ/kʷ`).
- [ ] **4.4 Annoter un lot d'entraînement/adaptation Phase B (2 à 4 h supplémentaires)** à partir des clips `verified=True` de `tutlait_souss[train]` pour permettre le fine-tuning supervisé.
- [ ] **4.5 Publier `OthmaneW/tachelhit-asr-bench` sur Hugging Face Datasets** avec les colonnes : `audio`, `text_latin`, `text_tifinagh`, `text_arabic` (quand disponible), `speaker_id`, `subregion`, `duration`, `split`, `license`.

**Critère de validation du Jalon 4 :** Dataset public sur Hugging Face avec Dataset Card complète, licence claire par clip et score d'accord inter-annotateurs mesuré.

---

### 🧠 Jalon 5 — Modèles de Transcription Phase B (`shi → shi`) & Multi-tâche (2 à 3 jours GPU)

**Objectif :** Établir les premières performances de référence sur `tachelhit-asr-bench`.

- [ ] **5.1 Évaluer la baseline Zero-Shot de transcription :**
  - [ ] `facebook/mms-1b-all` (adaptateur `shi` zero-shot, évalué après normalisation orthographique MMS→IRCAM).
  - [ ] `openai/whisper-large-v3-turbo` zero-shot (pour montrer que Whisper sans fine-tuning échoue à transcrire le Tachelhit).
- [ ] **5.2 Fine-tuner 2 familles d'architectures complémentaires sur le split `train` de Phase B :**
  1. **Fine-tuning d'adaptateur CTC sur `facebook/mms-1b-all`** (~2,5 M de paramètres entraînables seulement, converge extrêmement vite avec 2 à 4 h d'audio et hallucine zéro texte hors-audio !).
  2. **Fine-tuning `whisper-large-v3-turbo` (Transcription Latin IRCAM, ou Multi-tâche Transcription + Traduction Arabe)** :
     * Astuce multi-tâche élégante : utiliser `language="swahili"` ou un token langue inutilisé (ou le prompt `task="transcribe"` avec `language="french"`/`latin`) pour la sortie Latin IRCAM et `language="arabic"` pour la traduction Arabe sur un **seul et même modèle** !
- [ ] **5.3 Dériver automatiquement la sortie Tifinagh (`latin_to_tifinagh`)** et rapporter à la fois :
  - `WER / CER` en **Latin IRCAM**
  - `WER / CER` en **Néo-Tifinagh** (`ⵜⴰⵛⵍⵃⵉⵜ`)

**Critère de validation du Jalon 5 :** Premier modèle ouvert capable de transcrire la parole Tachelhit en Latin IRCAM et en Tifinagh, publié sur Hugging Face.

---

### 🌐 Jalon 6 — Industrialisation, Démo Hugging Face Spaces & Rapport Technique (2 à 3 jours)

**Objectif :** Rendre le projet immédiatement testable par n'importe qui dans son navigateur et valorisable académiquement / professionnellement.

- [ ] **6.1 Ajouter un module d'inférence propre (`src/tachelhit_asr/infer.py` + entrée CLI dans `pyproject.toml`) :**
  - [ ] Découpage automatique des audios longs (`> 30 s`) avec recouvrement ou VAD (Silero VAD).
  - [ ] Retourne un dictionnaire structuré : `{"latin": "...", "tifinagh": "...", "arabic": "..."}`.
- [ ] **6.2 Exporter le modèle Whisper en `faster-whisper` (CTranslate2)** pour une inférence ultra-rapide sur CPU.
- [ ] **6.3 Créer et déployer la démo Gradio (`app.py`) sur Hugging Face Spaces :**
  - [ ] Enregistrement micro en direct + upload fichier audio + 5 exemples audio pré-chargés représentatifs du Souss.
  - [ ] Affichage simultané des **3 sorties** :
    1. **ⵜⴰⵛⵍⵃⵉⵜ (Tifinagh)**
    2. **Tašlḥiyt (Latin IRCAM)**
    3. **العربية (Traduction Arabe)**
  - [ ] Bouton « Signaler / Proposer une correction » (optionnel, sauvegarde communautaire consentie pour une future v2 du dataset !).
- [ ] **6.4 Rédiger le court rapport technique (4 à 6 pages, format ACL / Interspeech / arXiv) :**
  - [ ] Problématique du Tachelhit oral vs ressources S2TT existantes.
  - [ ] Analyse du bruit d'alignement des datasets de films sous-titrés et protocole de nettoyage.
  - [ ] Construction de `tachelhit-asr-bench`, méthodologie d'annotation assistée par MMS + translittération déterministe Latin→Tifinagh, accord inter-annotateurs.
  - [ ] Comparaison expérimentale S2TT (`shi → ar`) et ASR (`shi → shi` : MMS-1B CTC vs Whisper), reproductible sur un seul GPU grand public 16 Go (AMD ROCm).

---

## 7. Cible finale du projet ("Definition of Done")

Le projet sera considéré comme **100 % finalisé et complet** lorsque les 5 livrables suivants seront en ligne et reliés entre eux :

1. 📦 **Dépôt GitHub `OthmaneW37/tachelhit-asr`** : code propre, tests automatisés passants, scripts reproductibles ROCm/CUDA, CLI d'inférence et fichiers `results/*.json` versionnés.
2. 🤗 **Modèle Phase A (`shi → ar`) sur Hugging Face** : poids publiés, métriques documentées (WER, CER, chrF, BLEU) sur `dahimi` et `tutlait_souss`, battant les baselines zero-shot et tiers.
3. 📚 **Dataset `OthmaneW/tachelhit-asr-bench` sur Hugging Face** : premier benchmark ouvert de transcription Tachelhit (Latin IRCAM + Tifinagh + Arabe parallèle sur le sous-ensemble Tutlait), avec mesure d'accord inter-annotateurs.
4. 🤗 **Modèle Phase B (`shi → shi`) sur Hugging Face** : modèle de transcription Tachelhit fine-tuné (MMS-1B et/ou Whisper) produisant Latin IRCAM et Néo-Tifinagh.
5. 🎙️ **Démo interactive Hugging Face Spaces + Rapport technique (PDF / arXiv)** : application publique temps réel affichant Tifinagh + Latin + Arabe à partir du microphone.
