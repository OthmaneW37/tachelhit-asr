# Guide d'utilisation (Windows + WSL)

Toutes les commandes se lancent depuis le dossier du projet, dans PowerShell.

## Tester la démo

Double-clique sur `demo.bat`, ou :

```powershell
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_demo.sh
```

Puis ouvre <http://localhost:7860> : enregistre ta voix ou dépose un fichier wav, flac, mp3 ou ogg/opus
(les messages vocaux WhatsApp sont en opus), et clique sur « Transcrire et traduire ».
Le premier essai est plus long, le temps de charger les modèles. `Ctrl+C` arrête la démo.

## Ligne de commande

```powershell
wsl -d Ubuntu-24.04 -u root -- bash -c "source scripts/env.sh; tachelhit-asr mon_audio.wav"
```

`--output arabic` ne donne que la traduction, `--json` produit une ligne JSON par fichier.

## Relancer les entraînements

```powershell
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_phase_a.sh   # parole -> arabe
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_phase_b.sh   # parole -> latin / tifinagh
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
