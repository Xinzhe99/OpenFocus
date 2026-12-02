<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Chaque pixel, depuis son image la plus nette.</strong></p>

<p align="center">
  Onze algorithmes de fusion, cinq options de recalage (dont aucune) et un espace de retouche lié à la source pour la macro, la microscopie et les piles industrielles. 16 bits de bout en bout, une CLI sans interface et une interface en douze langues.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Version"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Étoiles"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Licence : Apache 2.0 et conditions des modèles"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 pour le bureau et la CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Télécharger</a> ·
  <a href="../USER_MANUAL_FR.md">Documentation</a> ·
  <a href="../../CHANGELOG.md">Journal des modifications</a> ·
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
  <img src="../../assets/ui.png" alt="Interface d'OpenFocus" width="880">
</p>

## 📢 Actualités

> [!NOTE]
> **OpenFocus 2.1.2** ajoute la prise en charge des vidéos aux côtés des dossiers de piles dans le traitement par lots (bureau et CLI), des fenêtres de travail agrandissables et en plein écran avec F11 dont une carte de profondeur centrée sur l’aperçu avec éclairage dépliable, des aperçus plus rapides pour les grandes piles avec détail 1:1 à la demande, une meilleure réactivité dans Carte de profondeur, Comparaison, Retouche et Aperçu en direct, un décodage RAW, une fusion, un alignement et un streaming CUDA StackMFF V4 accélérés, une réparation améliorée des amas de défauts persistants, la gestion des PNG opaques à canal alpha et des mises à jour intégrées plus légères depuis 2.1.1 sous Windows, macOS Apple Silicon et Linux x86-64. [Télécharger](https://openfocus.top/#download) · [Journal des modifications](../../CHANGELOG.md#212---2026-12-02)

Les versions précédentes figurent dans le [journal des modifications](../../CHANGELOG.md).

📸 Si vous publiez des images créées avec OpenFocus, vous pouvez ajouter une mention telle que :

> Créé avec OpenFocus — https://github.com/Xinzhe99/OpenFocus

Ce n'est pas obligatoire, mais vivement apprécié.

<a id="features"></a>
## Fonctionnalités

<table>
<tr>
<td width="46%" valign="middle">

### Fusion IA

StackMFF V4 sélectionne ou combine en flux les pixels nets d’origine et estime la profondeur de mise au point. La démonstration illustre StackMFF V3.

[Méthodes de fusion →](../../docs/FUSION_METHODS.md) · [Banc d'essai →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 face au filtre guidé sur la même pile" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparaison par balayage

Faites glisser le séparateur pour comparer une image source au résultat fusionné.

[Manuel →](../USER_MANUAL_FR.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Comparaison A/B entre une image source et le résultat fusionné" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparaison de méthodes

Comparez les méthodes côte à côte et réutilisez le résultat ou les paramètres de votre choix.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Comparaison côte à côte de huit méthodes de fusion" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Carte de profondeur et 3D

Créez des cartes de profondeur avec huit méthodes compatibles, calibrez l’axe Z physique, mesurez des profils linéaires et hauteurs de marche (CSV), exportez des cartes PNG couleur ou TIFF float 32 bits et des surfaces 3D OBJ texturées.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Carte de profondeur et surface 3D de la même pile" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retouche liée à la source

Peignez des détails depuis les images sources sur le résultat, masquez des zones par image avant la fusion et enregistrez des projets de retouche reprenables avec leur historique annuler/rétablir. L'arrière-plan automatique remplace un arrière-plan empilé irrégulier par une vraie image et indique où aucune image n’était nette.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Espace de retouche avec image source et résultat" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Traitement par lots

Traitez plusieurs dossiers de piles et fichiers vidéo (MP4, AVI, MOV, MKV, WMV, FLV, WebM) à la fois, avec fusion groupée facultative et vérification des arrivées dans le dossier surveillé.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Boîte de dialogue de traitement par lots" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Barres d'échelle de publication

Ajoutez des barres d'échelle calibrées à partir des métadonnées TIFF ou saisies manuellement.

[Manuel →](../USER_MANUAL_FR.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Boîte de dialogue de barre d'échelle avec aperçu" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Légendes et libellés

Ajoutez des légendes et libellés avec une portée, une plage d'images et un style définis.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Gestionnaire de libellés avec aperçu" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Pilotable par un agent

Un agent peut piloter l'application via un canal local protégé par jeton.

[Protocole →](../AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Un agent pilote l'interface en direct" width="100%" /></picture></a>

</td>
</tr>
</table>

**Également inclus :**

- **Flux de travail** — navigateur de piles, courbe de netteté, zoom au pixel d’origine et loupe, ROI, masques d’exclusion par image, choix de la référence d’exposition, contrôle du dossier surveillé et réglages réutilisables.
- **Microscopie** — traitement 16 bits, piles Z TIFF et OME-TIFF, assemblage calibré de balayages microscopiques (TIFF/BigTIFF), équilibrage d’exposition RVB par canal, réparation automatique des défauts persistants, calibration et correction de poussières.
- **Formats et couleurs** — gestion des couleurs ICC d’affichage, fusion 16 bits en espace large pour profils mixtes, piles PNG RGBA transparentes et opaques, RAW/HEIC, vidéos et conservation des profils ICC.
- **CLI sans interface** — lots de dossiers et vidéos, intégration CLI darktable, recettes réutilisables, tri EXIF de mise au point, arrière-plan automatique, modes `--experimental` / `--legacy` et sortie JSON.
- **Projets et récupération** — sessions `.ofproj`, projets de retouche reprenables, masques d’exclusion enregistrés, annuler/rétablir et récupération après plantage.
- **Douze langues** — détection automatique et ajout par fichier `locales/<code>.py`.
- **Mémoire** — travail borné par trame/tuile, intermédiaires sur disque et chargement des modèles neuronaux uniquement à la demande.

OpenFocus A, B et C, le filtre guidé, GFG-FGF, DCT et DTCWT sont les méthodes de fusion stables. StackMFF V4 requiert **Activer les fonctions expérimentales** dans les Paramètres avancés ou `--experimental` en CLI ; StackMFF V1/V2/V3 requièrent **Activer les fonctions héritées** ou `--legacy`.

StackMFF V1–V4 s’exécutent avec l’ONNX Runtime fourni. **Paramètres → Composants d’accélération IA** installe TensorRT et PyTorch CUDA sur les systèmes Windows NVIDIA compatibles, PyTorch CUDA sous Linux NVIDIA et PyTorch MPS sur Apple Silicon. Avec l’accélération GPU activée, OpenFocus tente le moteur natif installé, puis un accélérateur ONNX Runtime, puis le CPU ; les diagnostics consignent le moteur utilisé. Voir [support GPU](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Installation

La [page de téléchargement d’OpenFocus](https://openfocus.top/#download) propose la dernière version stable de l’application de bureau pour Windows, macOS et Linux x86_64. Extrayez l’archive Linux, puis lancez `OpenFocus/OpenFocus`. Sous Linux, installez manuellement les mises à jour de l’application à partir de cette page.

Les mises à jour de l’application de bureau utilisent le canal stable par défaut. Pour recevoir les versions préliminaires, activez **Recevoir les mises à jour bêta** dans les paramètres avancés ou la boîte de dialogue de bienvenue. Retrouvez les versions précédentes et préliminaires sur [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Consultez le [manuel](../USER_MANUAL_FR.md) pour l'installation et le dépannage.

Sur Mac avec une puce Apple Silicon, la commande suivante installe l’application dans `~/Applications`. Sous Linux, elle installe la CLI sans interface graphique.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run # facultatif : aperçu
curl -fsSL https://openfocus.top/install.sh | sh
```

Sous Windows, lancez l'installateur depuis PowerShell :

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Téléchargement direct du programme d'installation Windows :

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Intégration d'agent

L'application de bureau démarre automatiquement un canal d'agent local protégé par jeton. Utilisez `openfocus ctl` pour des commandes typées ou des actions d'interface génériques sur la fenêtre en direct. Les agents peuvent charger des piles, rendre, exporter, ouvrir et remplir des boîtes de dialogue, répondre aux sélecteurs de fichiers, envoyer des événements souris et clavier et prendre des captures d'écran.

- Skill : [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Protocole et référence des commandes : [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- Exécuteur de bout en bout : `python tools/agent_gui_smoke.py --launch`
- Balayage de toutes les actions : `python tools/agent_action_sweep.py --launch`

### 💻 Utilisation en ligne de commande

Installez séparément la CLI avec `pip` sous Windows, macOS ou Linux. Elle offre le même traitement sans interface graphique.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Consultez le [manuel de la CLI](../USER_MANUAL_FR.md#14-interface-en-ligne-de-commande).

<a id="community"></a>
## Communauté et support

Des questions, idées ou commentaires ? Scannez le code QR pour rejoindre notre communauté Discord. Nous répondons dès que possible depuis Pékin (UTC+8).

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Code QR de la communauté OpenFocus sur Discord" width="260"></a>

- **Documentation** — [Manuel](../USER_MANUAL_FR.md) (douze langues) · [Journal](../../CHANGELOG.md) · [Performances](../PERFORMANCE.md) · [Méthodes de fusion](../FUSION_METHODS.md)
- **Citation** — [CITATION.cff](../../CITATION.cff) ; chaque version est archivée sur Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Retours** — ouvrez un [issue](https://github.com/Xinzhe99/OpenFocus/issues) pour les bogues, les idées et le travail sur les algorithmes
- **Crédits** — chaque algorithme de fusion et de recalage conserve sa licence de recherche d'origine ; StackMFF V3 se trouve sur [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Licence

L’application OpenFocus est publiée sous la [licence Apache, version 2.0](../../LICENSE). Voir [NOTICE](../../NOTICE). Les composants StackMFF ont leurs propres conditions de licence.

Les modèles réentraînés StackMFF V1 et V2, leurs poids et le code d’intégration et d’inférence associé sont soumis à la [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). L’autorisation écrite préalable du concédant est requise pour redistribuer ces composants, y compris les copies extraites d’OpenFocus, les intégrer dans des projets accessibles en dehors de votre organisation ou les utiliser à des fins commerciales.

La version originale de StackMFF V3 v2.0 incluse est sous licence MIT. Voir [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md) pour la provenance et les conditions de licence complètes.

<a id="developing"></a>
## Développement

Exécution depuis un clone :

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Empaquetage avec PyInstaller : [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Ajouter un algorithme de fusion ou de recalage : [CONTRIBUTING.md](../../CONTRIBUTING.md).
La [spécification d'extensibilité](../ALGORITHM_EXTENSIBILITY_SPEC.md) définit les contrats partagés de recalage, de paramètres, d'exécution et de persistance.

<a id="star-history"></a>
## ⭐ Historique des étoiles

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
