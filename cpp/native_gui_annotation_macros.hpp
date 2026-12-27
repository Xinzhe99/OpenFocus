#pragma once

#include <QString>
#include <QStringList>

namespace openfocus::native_gui {

// Bounded native watermark macro subset matching core/exif_macros.py tokens.
// Embedding: single-position and tiled modes. Unsupported scopes and malformed
// case variants fail closed during validation.
inline const QStringList& annotation_macro_tokens() {
    static const QStringList tokens = {
        QStringLiteral("value"), QStringLiteral("filename"), QStringLiteral("date"),
        QStringLiteral("date_compact"), QStringLiteral("time"), QStringLiteral("time_short"),
        QStringLiteral("time_ms"), QStringLiteral("datetime"), QStringLiteral("camera"),
        QStringLiteral("lens"), QStringLiteral("aperture"), QStringLiteral("shutter"),
        QStringLiteral("iso"), QStringLiteral("focal_length"), QStringLiteral("method"),
        QStringLiteral("frames"),
    };
    return tokens;
}

inline bool annotation_macro_token_exact(const QString& name) {
    return annotation_macro_tokens().contains(name);
}

// Exact Python-compatible token syntax: case-sensitive {name}.
inline bool annotation_text_has_supported_macro(const QString& text) {
    for (const QString& name : annotation_macro_tokens()) {
        if (text.contains(QStringLiteral("{") + name + QStringLiteral("}"))) return true;
    }
    return false;
}

// Any token spelling that differs only by case is treated as unsupported
// (fail-closed) rather than silently rendered as literal text.
inline bool annotation_text_has_macro_like_token(const QString& text) {
    for (const QString& name : annotation_macro_tokens()) {
        if (text.contains(QStringLiteral("{") + name + QStringLiteral("}"), Qt::CaseInsensitive)) {
            return true;
        }
    }
    return false;
}

// Validates the bounded subset: all 16 EXIF/file/render tokens are accepted in
// single and tiled modes, and wrong-case token spellings are rejected anywhere.
// Unknown braces remain literal text (Python parity).
inline bool annotation_macro_text_supported(const QString& text, const QString& mode) {
    const bool macrosAllowed = mode == QStringLiteral("single") || mode == QStringLiteral("tiled");
    for (const QString& name : annotation_macro_tokens()) {
        const QString token = QStringLiteral("{") + name + QStringLiteral("}");
        if (text.contains(token)) {
            if (!macrosAllowed) return false;
            if (text.count(token, Qt::CaseInsensitive) > text.count(token)) return false;
        } else if (text.contains(token, Qt::CaseInsensitive)) {
            return false;
        }
    }
    return true;
}

}  // namespace openfocus::native_gui
