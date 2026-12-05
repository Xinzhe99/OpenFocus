ALTER TABLE website_traffic_daily ADD COLUMN verified_download_attempts INTEGER CHECK (verified_download_attempts >= 0);
ALTER TABLE website_traffic_daily ADD COLUMN verified_download_completions INTEGER CHECK (verified_download_completions >= 0);
ALTER TABLE website_traffic_daily ADD COLUMN verified_download_views INTEGER CHECK (verified_download_views >= 0);
ALTER TABLE website_traffic_daily ADD COLUMN verified_download_converted_views INTEGER CHECK (verified_download_converted_views >= 0);

CREATE TABLE website_download_verification_visits (
  id TEXT PRIMARY KEY NOT NULL,
  day TEXT NOT NULL,
  expires_at INTEGER NOT NULL,
  converted INTEGER NOT NULL DEFAULT 0 CHECK (converted IN (0, 1))
) WITHOUT ROWID;
CREATE INDEX website_download_verification_visits_expiry ON website_download_verification_visits (expires_at);

CREATE TABLE website_download_verification_attempts (
  id TEXT PRIMARY KEY NOT NULL,
  visit_id TEXT NOT NULL REFERENCES website_download_verification_visits (id) ON DELETE CASCADE,
  day TEXT NOT NULL,
  bytes INTEGER CHECK (bytes > 0),
  completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1) AND (completed = 0 OR bytes IS NOT NULL))
) WITHOUT ROWID;
CREATE INDEX website_download_verification_attempts_visit ON website_download_verification_attempts (visit_id);

CREATE TRIGGER website_download_verification_count_view
AFTER INSERT ON website_download_verification_visits
BEGIN
  INSERT INTO website_traffic_daily
    (day, page_views, download_starts, verified_download_views, verified_download_converted_views)
  VALUES (NEW.day, 0, 0, 1, 0)
  ON CONFLICT (day) DO UPDATE SET
    verified_download_views = COALESCE(verified_download_views, 0) + 1,
    verified_download_converted_views = COALESCE(verified_download_converted_views, 0);
END;

CREATE TRIGGER website_download_verification_count_attempt
AFTER INSERT ON website_download_verification_attempts
BEGIN
  INSERT INTO website_traffic_daily
    (day, page_views, download_starts, verified_download_attempts, verified_download_completions)
  VALUES (NEW.day, 0, 0, 1, 0)
  ON CONFLICT (day) DO UPDATE SET
    verified_download_attempts = COALESCE(verified_download_attempts, 0) + 1,
    verified_download_completions = COALESCE(verified_download_completions, 0);
END;

CREATE TRIGGER website_download_verification_count_completion
AFTER UPDATE OF completed ON website_download_verification_attempts
WHEN OLD.completed = 0 AND NEW.completed = 1
BEGIN
  UPDATE website_traffic_daily
  SET verified_download_completions = verified_download_completions + 1
  WHERE day = NEW.day;

  UPDATE website_traffic_daily
  SET verified_download_converted_views = verified_download_converted_views + 1
  WHERE day = (SELECT day FROM website_download_verification_visits WHERE id = NEW.visit_id AND converted = 0);

  UPDATE website_download_verification_visits SET converted = 1 WHERE id = NEW.visit_id AND converted = 0;
END;
