"""Retouch continuation controls and progress messages."""

_KEYS = (
    "save", "save_tip", "saving", "saved", "save_failed", "open", "loading", "open_failed",
)

_TEXT = {
    "en": (
        "Save Resumable Project…",
        "Save the original result, source frames and undo/redo history. Open the project to continue retouching.",
        "Saving the retouch project…",
        "Retouch project saved",
        "Could not save the retouch project. Your edits are still open.",
        "Open Retouch Project",
        "Verifying the retouch images and restoring history…",
        "Could not open the retouch project.",
    ),
    "zh": (
        "保存可继续编辑的项目…",
        "保存原始融合结果、源帧及撤销和重做历史。打开该项目即可继续修图。",
        "正在保存修图项目…",
        "修图项目已保存",
        "无法保存修图项目。当前编辑仍然保留。",
        "打开修图项目",
        "正在验证修图图像并恢复历史…",
        "无法打开修图项目。",
    ),
    "de": (
        "Fortsetzbares Projekt speichern…",
        "Speichert das Originalergebnis, die Quellbilder und den Bearbeitungsverlauf. Öffnen Sie das Projekt, um weiterzuarbeiten.",
        "Retuscheprojekt wird gespeichert…",
        "Retuscheprojekt gespeichert",
        "Das Retuscheprojekt konnte nicht gespeichert werden. Ihre Bearbeitungen bleiben geöffnet.",
        "Retuscheprojekt öffnen",
        "Retuschebilder werden geprüft und der Verlauf wird wiederhergestellt…",
        "Das Retuscheprojekt konnte nicht geöffnet werden.",
    ),
    "fr": (
        "Enregistrer le projet pour le reprendre…",
        "Enregistre le résultat original, les images sources et l’historique des retouches. Ouvrez le projet pour poursuivre le travail.",
        "Enregistrement du projet de retouche…",
        "Projet de retouche enregistré",
        "Impossible d’enregistrer le projet de retouche. Vos modifications sont toujours ouvertes.",
        "Ouvrir un projet de retouche",
        "Vérification des images et restauration de l’historique des retouches…",
        "Impossible d’ouvrir le projet de retouche.",
    ),
    "es": (
        "Guardar proyecto para continuar…",
        "Guarda el resultado original, las imágenes de origen y el historial de cambios. Abre el proyecto para seguir retocando.",
        "Guardando el proyecto de retoque…",
        "Proyecto de retoque guardado",
        "No se pudo guardar el proyecto de retoque. Los cambios siguen abiertos.",
        "Abrir proyecto de retoque",
        "Verificando las imágenes y restaurando el historial de retoque…",
        "No se pudo abrir el proyecto de retoque.",
    ),
    "ja": (
        "再開できるプロジェクトを保存…",
        "元の結果、ソースフレーム、元に戻す・やり直しの履歴を保存します。プロジェクトを開くとレタッチを再開できます。",
        "レタッチプロジェクトを保存中…",
        "レタッチプロジェクトを保存しました",
        "レタッチプロジェクトを保存できませんでした。編集中の内容は保持されています。",
        "レタッチプロジェクトを開く",
        "画像を検証してレタッチ履歴を復元中…",
        "レタッチプロジェクトを開けませんでした。",
    ),
}

RETOUCH_PROJECT_TRANSLATIONS = {
    language: {"retouch_project_" + key: value for key, value in zip(_KEYS, values)}
    for language, values in _TEXT.items()
}
