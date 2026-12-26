#pragma once

#include <QList>
#include <QObject>
#include <QString>
#include <QStringList>

class QComboBox;
class QDialog;
class QDoubleSpinBox;
class QLabel;
class QListWidget;
class QMenu;
class QPushButton;
class QSpinBox;
class QWidget;

namespace openfocus::native_gui {

struct ProfileValues {
    int method = 1;
    int radius = 8;
    int feather = 3;
    double smoothing = 4.0;
    int align = 0;
    int exposure = 0;
    int threads = 0;
    int format = 0;
    int quality = 90;
};

struct ProfileControls {
    QComboBox* method = nullptr;
    QSpinBox* radius = nullptr;
    QSpinBox* feather = nullptr;
    QDoubleSpinBox* smoothing = nullptr;
    QComboBox* align = nullptr;
    QComboBox* exposure = nullptr;
    QSpinBox* threads = nullptr;
    QComboBox* format = nullptr;
    QSpinBox* quality = nullptr;
};

// Named parameter profiles backed by QSettings (key native-gui/profiles as JSON).
// Captures and applies fusion/alignment/exposure/thread/export-format/quality
// controls; validates names and value ranges against the live control limits.
class ProfileController final : public QObject {
public:
    explicit ProfileController(
        const QString& settingsFile,
        const ProfileControls& controls,
        QWidget* parentWindow = nullptr);
    ~ProfileController() override;

    void addToMenu(QMenu* menu);
    void openDialog();

    bool saveProfile(const QString& name, QString* error = nullptr);
    bool applyProfile(const QString& name, QString* error = nullptr);
    bool deleteProfile(const QString& name, QString* error = nullptr);
    bool reloadProfiles(QString* error = nullptr);

    QStringList profileNames() const;
    int profileCount() const;
    bool hasProfile(const QString& name) const;
    ProfileValues captureCurrent() const;

    static QString validateName(const QString& raw, const QStringList& existing);

private:
    struct Entry {
        QString name;
        ProfileValues values;
    };

    void loadFromSettings();
    bool writeToSettings(QString* error);
    void sortEntries();
    Entry* findEntry(const QString& name);
    const Entry* findEntry(const QString& name) const;
    void ensureDialog();
    void refreshDialog();
    void updateDialogButtons();
    QString selectedName() const;
    void promptSaveProfile();
    void applySelectedProfile();
    void deleteSelectedProfile();

    QString m_settingsFile;
    ProfileControls m_controls;
    QWidget* m_parentWindow = nullptr;
    QList<Entry> m_entries;
    QDialog* m_dialog = nullptr;
    QListWidget* m_list = nullptr;
    QLabel* m_countLabel = nullptr;
    QPushButton* m_applyButton = nullptr;
    QPushButton* m_deleteButton = nullptr;
};

// Synthetic smoke check: saves a non-default profile into settingsFile, rejects
// invalid names/ranges, restarts the controller, applies the profile back to
// the live controls, deletes it, and restores original control values.
bool run_profiles_smoke(const ProfileControls& controls, const QString& settingsFile, QString* error);

// Smoke entry for the GUI main loop: prints the error and exits with status 2
// when the profiles/settings check fails.
bool run_profiles_smoke_or_exit(const ProfileControls& controls, const QString& settingsFile);

}  // namespace openfocus::native_gui
