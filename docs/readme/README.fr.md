<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Une nouvelle ère pour les stations de travail professionnelles de focus stacking.</strong></p>

<p align="center">
  Onze algorithmes de fusion, cinq modes d'alignement, aperçu en direct interactif, surfaces 3D de profondeur et retouche liée aux sources pour la macro, la microscopie et l'industrie — 16 bits de bout en bout, CLI headless et interface en douze langues.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3fb950" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%26%20Intel-000000?logo=apple&logoColor=white" alt="macOS (Apple Silicon / Intel)">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Télécharger</a> ·
  <a href="../USER_MANUAL_FR.md">Documentation</a> ·
  <a href="../../CHANGELOG.md">Journal</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <strong>Français</strong> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.pt.md">Português</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="Interface OpenFocus avec pile démo 2K de 29 images et comparaison par volet" width="880"><br>
  <sub>Photographie de la pile démo © 悦悦GAKU · accessible via <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 Nouveautés

> [!NOTE]
> **OpenFocus 2.1.4** apporte la fusion OpenFocus A/B/C accélérée par GPU, l'aperçu en direct interactif, l'export 3D et HTML5 de profondeur, les masques d'exclusion par image, l'export vidéo de pile, l'OME-TIFF et l'assemblage calibré, la gestion ICC d'écran, l'intégration CLI darktable et la pile démo 2K à la demande. [Télécharger](https://openfocus.top/#download) · [Journal](../../CHANGELOG.md)

📸 Si vous publiez des images créées avec OpenFocus, merci (sans obligation) d'ajouter une mention telle que :

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Fonctionnalités

<table>
<tr>
<td width="46%" valign="middle">

### Fusion rapide & Aperçu en direct

Ajustez rayon, lissage et contour d'OpenFocus A/B/C en temps réel avec vue scindée avant le rendu pleine résolution.

[Méthodes →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Aperçu en direct ajustant les paramètres OpenFocus B" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparateur glissant & inspection 1:1

Parcourez la pile le long de la courbe de netteté, glissez la ligne A/B entre source et résultat et contrôlez les pixels 1:1.

[Manuel →](../USER_MANUAL_FR.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Comparaison A/B glissante et inspection 1:1" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparaison des méthodes

Calculez méthodes classiques et IA en une fois et comparez-les côte à côte sur le même recadrage. Adoptez le meilleur résultat ou ses réglages.

[Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Comparaison côte à côte des méthodes de fusion" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Carte de profondeur, 3D & mesures

Estimez la profondeur sur huit méthodes, calibrez l'axe Z physique, mesurez profils et hauteurs (CSV) et exportez en TIFF float 32 bits, OBJ texturé, stéréo ou HTML 3D.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Carte de profondeur et visionneuse 3D" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retouche liée aux sources & Arrière-plan auto

Peignez les détails depuis les images sources avec zoom/panoramique synchronisés, annulation par trait, calques de netteté/profondeur, Auto Background et projets reprenables.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Espace de retouche double vue et pellicule" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Masques d'exclusion & sélection de pile

Sélectionnez des plages, définissez la référence d'exposition et peignez des masques d'exclusion par image avant la fusion.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Pinceau de masque d'exclusion par image" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Traitement par lots, File & Dossier surveillé

Traitez dossiers et vidéos ensemble avec fusion par sous-piles, file de rendu persistante et révision automatique des arrivées.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Traitement par lots avec dossiers et vidéos" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Vidéo de pile, barres d'échelle & habillages

Ajoutez barres d'échelle calibrées, légendes et filigranes avec aperçu, ou exportez les piles en MP4/HEVC/ProRes/GIF et TIFF multipage.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Barres d'échelle, filigrane et export vidéo de pile" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Application pilotable par agent

Automatisez l'application via un canal local protégé par jeton (<code>openfocus ctl</code>) pour charger, rendre et capturer.

[Protocole →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Un agent pilote l'interface graphique via openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Également inclus :**

- **Microscopie & assemblage** — piles Z OME-TIFF 16 bits, assemblage calibré (TIFF/BigTIFF) et réparation automatique des pixels défectueux persistants. Activez les fonctions expérimentales dans les paramètres avancés pour utiliser l’assemblage.
- **RAW & gestion des couleurs** — décodage RAW/HEIC, dématriçage AHD natif, gestion ICC d'affichage et fusion 16 bits à profils mixtes.
- **CLI headless & darktable** — recettes réutilisables, tri EXIF, entrées vidéo, workflow darktable, `--dry-run`, `--resume` et sortie JSON.
- **Projets & reprise** — masques enregistrés, projets de retouche reprenables, annuler/rétablir, reprise après crash et 12 langues.

**Méthodes & exécution :**

- **Fusion & alignement** — 7 méthodes classiques stables (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), **StackMFF V4** expérimental (`--experimental`), **StackMFF V1–V3** hérités (`--legacy`) et 5 modes d'alignement. Voir [méthodes de fusion](../../docs/FUSION_METHODS.md).
- **Accélération** — GPU OpenCL + CPU natif pour les méthodes classiques ; ONNX Runtime intégré plus packs optionnels TensorRT, PyTorch CUDA et MPS avec repli CPU automatique. Voir [support GPU](../../docs/GPU_SUPPORT.md).
- **Grandes piles** — décodage complet indépendant des sources (jamais remplacé par les aperçus), tuilage adaptatif et cache disque bornent la mémoire.

<a id="install"></a>
## ⬇️ Installation

Téléchargez les versions Windows x64, macOS (Apple Silicon / Intel) et Linux x86-64 sur le [site OpenFocus](https://openfocus.top/#download) ou [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Installation terminal sur macOS (Apple Silicon / Intel) ou Linux (CLI headless) :

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Installation PowerShell sur Windows :

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Télécharger uniquement l'installateur Windows :

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Voir le [manuel utilisateur](../USER_MANUAL_FR.md#16-troubleshooting) pour le premier lancement.

### 🤖 Intégration agent

L'application ouvre automatiquement un canal local protégé par jeton. Utilisez `openfocus ctl` (avec `PyQt6` depuis PyPI) pour piloter la fenêtre.

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Ligne de commande

Installez la CLI headless sur Windows, macOS ou Linux :

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Nettoyage automatique d'arrière-plan en conservant la fusion initiale et la carte des zones manquantes :

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Les dossiers utilisent les pas EXIF lorsqu'ils existent, sinon l'ordre naturel des noms (`--frame-order name`). Voir le [manuel CLI](../USER_MANUAL_FR.md#14-command-line-interface).

<a id="community"></a>
## Communauté & Support

Questions ou retours ? Rejoignez Discord ou WeChat (réponses depuis Pékin, UTC+8).

- **Docs** — [User Manual](../USER_MANUAL_FR.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Citation** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **Retours** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

<table>
  <tr>
    <th align="center">WeChat group</th>
    <th align="center">Official account</th>
    <th align="center">Discord</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-group" alt="WeChat group QR" width="260"></td>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-official-account" alt="WeChat official account QR" width="260"></td>
    <td align="center" valign="top"><a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Discord QR" width="260"></a></td>
  </tr>
</table>

**Soutenir OpenFocus :** Si OpenFocus vous est utile, offrez-nous un café via Alipay ou [PayPal](https://paypal.me/XinZEN0602) en indiquant votre pseudo.

<table>
  <tr>
    <th align="center">Alipay · China</th>
    <th align="center">PayPal · International</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/alipay" alt="Alipay QR" width="260"></td>
    <td align="center" valign="top"><a href="https://paypal.me/XinZEN0602"><img src="https://account.openfocus.top/v1/qr/paypal" alt="PayPal QR" width="260"></a><br><a href="https://paypal.me/XinZEN0602">PayPal</a></td>
  </tr>
</table>

<a id="license"></a>
## Licence

OpenFocus — incluant l'application desktop et CLI, **OpenFocus A, B et C**, ainsi que les modèles et wrappers **StackMFF** (V1–V4) — est distribué sous licence [Apache License, Version 2.0](../../LICENSE). Voir [NOTICE](../../NOTICE).

Les autres algorithmes de fusion et d'alignement inclus (Guided Filter, GFG-FGF, DCT, DTCWT et méthodes OpenCV) ainsi que les bibliothèques tierces restent soumis à leurs licences respectives ; voir [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Développement

Lancer depuis les sources :

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Installer les outils de développement et lancer les tests :

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Exécution parallèle utilisée en CI :

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

En environnement sans écran, définissez `QT_QPA_PLATFORM=offscreen`. Les descripteurs se trouvent dans `core/algorithms.py`, le traitement partagé dans `core`/`utils` et l'orchestration UI dans `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Historique des étoiles

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
