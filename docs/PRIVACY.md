# Privacy Policy

OpenFocus does not upload your images, file names or project data. Desktop
usage reporting is enabled by default when no preference exists. An existing
explicitly disabled preference stays disabled. Change the switch in
**Settings → Advanced Settings → General → Share usage statistics**, then
choose **OK**. Cancel, Esc or closing Advanced Settings discards the draft.
Usage statistics are independent of account sign-in and diagnostic reporting.

## Network access

- **Update checks and release notes** — the desktop app requests release metadata
  and notes from `openfocus.top` automatically (at most once per day) or when
  the user checks manually. Background checks are quiet. Requests include
  standard HTTP headers and network information such as the IP address.
- **Update download** — a supported desktop build may automatically download a
  newer release from `openfocus.top` while idle; installation requires the user
  to choose to restart and update. For builds that cannot update in place, the
  app can download a Windows or macOS installer and check its size and SHA-256
  before asking the user to run it, or open the website download page.
- **Sponsor placement** — when the desktop status bar first appears and every
  five minutes while it is visible, OpenFocus requests the public sponsor
  placement from `account.openfocus.top/v1/sponsor-placement`. Changing the
  interface language while the status bar is visible also refreshes it. The
  request sends the interface language and standard network information such as
  the IP address. It carries no cookies, account credentials or installation ID.
- **Sponsor acknowledgments** — opening **Support Us** requests the public list
  from `account.openfocus.top` without account credentials or an installation
  ID. Only display names approved for public acknowledgment are published.
  The payment QR codes are bundled and available offline.
- **Usage reporting** — while enabled, the desktop app sends a domain-separated
  SHA-256 hash of a random 256-bit installation seed, the app version and the
  operating system to `openfocus.top`, normally no more than once every 24 hours
  after a successful report, to estimate active installations. Each startup also
  posts one anonymous `account.openfocus.top/v1/telemetry/heartbeat` request with
  a second, heartbeat-specific hash of the same seed plus the app version,
  platform, release channel, interface language and a new-run flag. The seed is
  random and never derived from hardware, and the raw seed stays on the PC:
  usage reporting and `GET /v1/client-config` rollout scoping receive one hash,
  heartbeats receive the other, so the two services cannot correlate an install.
  When usage statistics are enabled, both desktop and CLI runs also send
  anonymous, non-PII feature and algorithm outcomes to
  `account.openfocus.top/v1/telemetry/events` — including feature name,
  outcome, source surface, fusion and alignment algorithm IDs, image
  dimensions, layer count, format category and bit depth, compute backend, GPU
  fallback flag, duration, and allowlisted error category, without any account
  credentials or installation ID. The server immediately aggregates these
  events into daily bucketed counters and stores no individual event rows.
  Filenames, folder paths, image pixels, EXIF/camera serials, project data,
  free-text error messages and diagnostic logs are never part of usage
  reporting. Turning the setting off immediately clears any buffered telemetry
  events, deletes the local installation seed, the legacy installation ID and
  the send timestamp, and stops future reports; enabling it again creates a new
  seed. Closing the application performs at most one bounded flush of buffered
  non-PII events and cancels future reports; a request already in flight may
  still complete. With `OPENFOCUS_DISABLE_TELEMETRY=1` in its environment, a
  desktop run sends none of these reports, whatever the saved setting is.
- **Client configuration** — the desktop requests
  `account.openfocus.top/v1/client-config` for notices, release policy, feature
  flags and the telemetry gate, sending the app version, platform, channel and
  interface language. Turning usage statistics off, or
  `OPENFOCUS_DISABLE_TELEMETRY=1`, does not stop this request. It carries the
  client-config installation hash described above only while usage statistics
  are enabled in the settings and an installation seed exists; the environment
  variable does not remove the hash. No account credentials are sent.
- **Account** — sign-in is optional: the desktop workspace opens for every
  anonymous user and no trial limits it. **Help → Sign in to OpenFocus** opens
  the account dialog whenever you want account or community features. A saved
  session permits offline use until sign-out or removal.
  Email, GitHub or Google sign-in uses your browser and `account.openfocus.top`.
  The account service receives the verified email and identity needed for sign-in.
  You can sign out or delete your account. Authentication credentials are stored
  locally and are excluded from diagnostic reports. Signing out also requests
  server session revocation. If local credential removal fails, the account
  dialog reports incomplete cleanup and offers a retry. Signing out in memory
  leaves the credentials on disk in that case.
  OpenFocus uses a device ID to recognize desktop registrations and manage
  their sessions. The computer name is a display label. On Windows, installed,
  portable, source and recognized preview builds run by the same user share the
  device ID in `%LOCALAPPDATA%\OpenFocus\account-device`. When signing in,
  OpenFocus also sends a product-specific hash of the Windows installation
  identifier and any existing device IDs it finds in local OpenFocus profiles.
  The raw Windows identifier stays on the PC. The service scopes the key to
  the signed-in account and uses it to reuse the same registration. An updated
  portable build can carry over its prior ID when it restores a saved session.
  Each profile keeps its own credentials. Explicit session paths and macOS
  and Linux builds keep profile-local device IDs.
  Account requests include the app version, operating system, and a random ID
  and start time for the current app run.
- **Error reports** — you can review and send a sanitized report while signed in or
  anonymously. **Automatically send error reports** is checked by default in
  **Settings → Advanced Settings → General**, and automatic delivery needs no
  account: in release builds an enabled automatic report is uploaded
  anonymously even while signed out. Your saved choice also applies after
  restarting or resetting other settings. When enabled, the app stores a
  sanitized report when it logs an error and attempts delivery in the background.
  At startup the app can offer a previous native crash or an uncaught Python
  exit for review. Sending either requires confirmation. Automatic reports are
  skipped for development runs. Report metadata includes the build channel.
  Failed sign-in attempts can locally queue a separate report containing only
  the sign-in method, stage, error category, elapsed time, optional HTTP
  status, and available service correlation IDs. The IDs identify an app
  run or request. The queue persists across restarts and these reports are
  delivered anonymously. An explicit opt-out keeps sign-in diagnostics in the
  ordinary local log.
  Other diagnostic reports exclude sign-in events from their log history.
  Reports can include a separate random report installation ID, software and
  system versions, selected hardware details, image counts and dimensions, the
  order of supported interface actions, control IDs and canvas gesture
  coordinates, effective processing options and numeric settings, error types
  and selected application stack locations. Native crash reports can include
  allowlisted OpenFocus file and function names and line numbers, but not raw
  crash text, memory addresses, user file names or paths. Reports exclude image
  pixels, image and project files, credentials and arbitrary user-entered text.
  Render-child errors may include a fixed error category, origin and last
  reported render stage; that stage does not establish where the error occurred.
  Rejected memory admissions may include a fixed unknown or insufficient status
  and bounded required, available, total and ceiling byte counts. On Windows,
  reports can also include system and process commit headroom when measured.
  An unavailable memory measurement is omitted, not reported as zero. A Python
  traceback may include the timestamp from its immediately preceding error log
  header when available. Arbitrary error messages and source code are excluded.
  Reports retain at most the most recent 2,000 recognized events from a bounded
  log tail and indicate detected omissions; older rotated logs may already be gone.
  Up to three reports can await delivery on disk, with priority for manual
  reports and up to three delivery attempts per entry. Account-linked reports
  are retried only with the same account. Turning automatic reporting off revokes permission
  for requests that have not yet been authorized to start and removes queued
  automatic reports. A request already authorized to start may still complete;
  previously received reports are not immediately deleted. Manually submitted
  reports may still be retried. Queue transactions coordinate processes sharing
  the same local profile; a setting change is not broadcast to other running
  processes.
- **Website downloads** — when website statistics are enabled, the site keeps
  daily aggregate homepage views, download starts by package platform and initial
  stable download requests, including direct requests, retries and failures.
  Optional detailed statistics group starts by date, version, asset type, route
  and source. The server does not count the end of a transfer as a completed save.
  Supported browsers can offer an optional verified save for mirrored packages.
  This option counts eligible homepage visits and uses a random ID for each such
  visit and a random receipt ID for each tracked attempt. The IDs are valid for
  24 hours and expired records are removed by daily cleanup. A save counts only
  when the browser receives the declared byte count, successfully saves the file
  and delivers its receipt. Ordinary links, GitHub redirects and resumed requests
  have no verified save count. This measurement uses no cookies, persistent
  identifiers or local file paths and does not observe installation.
- **Headless CLI** — makes no account, update, or active-installation ping
  requests. When the shared **Share usage statistics** (`usage/enabled`)
  preference is enabled, completed CLI runs send anonymous non-PII feature and
  algorithm outcomes (including image dimensions, layer count, format category,
  compute backend, and duration, which the server immediately aggregates into
  daily bucketed counters) to `account.openfocus.top/v1/telemetry/events`
  before exit (bounded to 2 seconds). Turning the setting off also disables CLI
  telemetry. To disable reporting for a CLI process without changing the saved
  preference, set `OPENFOCUS_DISABLE_TELEMETRY=1` in its environment.

Network requests include standard HTTP
headers and network information such as the IP address. Cloudflare may retain
its own request logs independently of the analytics database.

Desktop requests made by the Python network clients use the system proxy
settings or `HTTP_PROXY` and `HTTPS_PROXY`, with `ALL_PROXY` as a fallback and
`NO_PROXY` for exceptions. These clients require HTTP proxies. If a request
would use a SOCKS proxy, it fails without connecting directly. The status-bar
sponsor request uses Qt networking, and browser sign-in and links use your
browser's network settings.

## Analytics retention

The analytics database stores daily active-installation usage records for up to
90 UTC calendar days, and aggregated daily feature and algorithm telemetry
counters for up to 180 Beijing calendar days; no individual telemetry event
rows, IP addresses, user agents or hardware identifiers are stored. Operational
failures can delay deletion. Turning off usage reporting does not immediately
remove records already received. Aggregated download counts are retained until
an operator deletes them. See the [website operations
guide](WEBSITE_OPERATIONS.md#website-traffic-totals) for details.

Error-report bundles are deleted after 90 days without activity; report index
records and events are deleted after 180 days. Account deletion removes reports
linked to that account. Anonymous reports use the independent report installation
ID and follow the same retention schedule.

## Data stored locally

Settings, recent-file lists, recovery data and image caches are stored on the
local machine (in portable mode, beside the executable). Image and project data
are not uploaded. When usage reporting is enabled, its random 256-bit
installation seed (`usage/install_seed`) is also stored locally; only its
domain-separated SHA-256 hashes leave the machine, and turning usage reporting
off deletes the seed along with any legacy installation ID and send timestamp.

Detailed session logs are written locally. Open **Help → Report a Problem → Open Logs Folder** to
find them. They rotate at approximately 1 MB per file with three backups per process, and
inactive process logs expire after 14 days. Local logs may contain source/output
paths and final-pixel checksums. Usage statistics never read these logs. A local
feedback export may include up to 20 MB of recent log tails and should be reviewed
before sharing. The separate error-report bundle contains only the sanitized
fields described above; raw logs and local feedback exports are not uploaded.
If the log directory is unavailable, new native crash files use a private,
profile-specific temporary directory and follow the same inactive-process
retention period. Older crash files left directly in the system temporary
directory cannot be attributed safely to a profile and are not discovered
automatically; they can be located and exported manually for support.

## Contact

Open an issue at <https://github.com/Xinzhe99/OpenFocus/issues>.
