# Guide d'utilisation (Windows + WSL)

Toutes les commandes se lancent depuis le dossier du projet, dans PowerShell.

## Tester la démo

Double-clique sur `demo.bat`, ou :

```powershell
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_demo.sh
```

Puis ouvre <http://localhost:7860> : enregistre ta voix ou dépose un fichier wav, flac, mp3 ou ogg/opus
(les messages vocaux WhatsApp sont en opus), et clique sur « Transcrire et traduire ».
Tu obtiens **4 sorties** : **Tifinagh (`ⵜⴰⵛⵍⵃⵉⵜ`)**, **Latin IRCAM**, **Traduction Arabe** et **Traduction Française** (via la cascade `MMS v2 + KenLM → NLLB-200 adapté au Souss`).
Le premier essai est plus long, le temps de charger les modèles. `Ctrl+C` arrête la démo.

## Ligne de commande

```powershell
wsl -d Ubuntu-24.04 -u root -- bash -c "source scripts/env.sh; tachelhit-asr mon_audio.wav"
```

Options utiles :
- `--output tifinagh latin` ou `--output arabic french` pour choisir les sorties ;
- `--latin-model hf-audio/omniasr-llm-1b-v2` pour tester **Meta Omnilingual ASR v2** (`shi_Latn`, licence Apache-2.0 commerciale) ;
- `--lm ""` pour désactiver le modèle de langue KenLM (décodage greedy) ;
- `--json` produit une ligne JSON par fichier.

## Collecter des voix du Souss (toi + famille/amis)

```powershell
wsl -d Ubuntu-24.04 -u root -- bash -c "cd /mnt/c/Users/othma/Downloads/tachelhit-asr; source scripts/env.sh; python scripts/record_app.py"
```

Puis ouvre <http://localhost:7862> : 20 phrases phonétiquement riches + 5 questions ouvertes de parole spontanée, pensées pour des micro-sessions de **5 à 10 min par locuteur** (en variant les voix et villes du Souss). Les clips WAV 16 kHz et le manifeste sont enregistrés dans `data/recordings/`.

## Relancer les entraînements

```powershell
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_phase_a.sh    # Whisper parole -> arabe
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_phase_b.sh    # MMS v1 parole -> latin / tifinagh
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_phase_b_v2.sh # MMS v2 semi-supervisé + KenLM
```

Garde la fenêtre ouverte : WSL peut s'arrêter quand plus aucune fenêtre ne l'utilise. Les étapes déjà
terminées sont sautées ; pour refaire un entraînement, supprime son dossier dans `outputs/` et ses
scores dans `results/`.

**Place disque :** pendant un entraînement, Windows agrandit son fichier d'échange d'environ 10 Go sur C:
(il le réduit ensuite). Prévois 15 Go libres ; les scripts s'arrêtent d'eux-mêmes sous 1 Go.

## Annoter le benchmark de transcription

```powershell
wsl -d Ubuntu-24.04 -u root -- bash -c "source scripts/env.sh; python -m tachelhit_asr.bench --split test"
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_annotate.sh
```

La première commande écrit un brouillon pour chaque clip (déjà fait pour les 150 clips de test) ; la seconde ouvre l'outil de correction sur
<http://localhost:7861>. Les corrections vont dans `data/bench/annotations.jsonl` : pense à commiter ce
fichier, c'est le seul travail qu'aucune commande ne peut refaire.
Les règles d'écriture sont dans [TRANSCRIPTION_GUIDE.md](TRANSCRIPTION_GUIDE.md).
