-- NULL preserves dates with no download outcome measurement.
ALTER TABLE website_traffic_daily ADD COLUMN download_clicks INTEGER CHECK (download_clicks >= 0);
ALTER TABLE website_traffic_daily ADD COLUMN download_completions INTEGER CHECK (download_completions >= 0);
ALTER TABLE website_traffic_daily ADD COLUMN download_tracking_views INTEGER CHECK (download_tracking_views >= 0);
