# KAWAL Dashboard Deployment and Runbook (2026-12-17)

Status: the Laravel Rust dashboard is live over HTTPS at
`https://kawal.hiiamanop.my.id` and the city board responds at
`https://kawal.hiiamanop.my.id/cities/bandung`. The owner added the public
hostname to the existing Cloudflare Tunnel. The apex `hiiamanop.my.id` is not
configured as a dashboard hostname. Telaah remains healthy at
`https://telaah.hiiamanop.my.id`.

## Runtime layout

- Host: `webos`, Fedora 45, user `ahmad`.
- Source mirror: `/Users/ahmad/Projects/kawal-dashboard` with local Git history.
- Server application directory: `/home/ahmad/workspace/kawal-dashboard`.
- Release binary: `target/release/kawal-dashboard` (Laravel Rust 0.4, `rustc 1.100.0`).
- Frontend assets: `public/build/` built by `npm run build` with Node `v26.13.1`.
- Database: SQLite at `storage/app/database.sqlite` with WAL and normal sync.
- Bind address: `100.89.13.81:4000` (Tailscale interface only, not LAN or loopback).
- Production environment file: `/home/ahmad/workspace/kawal-dashboard/.env`
  with mode 600. It sets `APP_ENV=production`, `APP_DEBUG=false`,
  `APP_URL=https://hiiamanop.my.id`, `SERVER_HOST=100.89.13.81`,
  `SERVER_PORT=4000`, `LOG_CHANNEL=stderr`, and `SESSION_SECURE_COOKIE=true`.
  Laravel Rust trusts `APP_URL` and its subdomains, so the live
  `kawal.hiiamanop.my.id` host is accepted while the apex remains trusted too.
- Systemd user unit: `/home/ahmad/.config/systemd/user/kawal-dashboard.service`,
  enabled with `Restart=always`, `RestartSec=3`, and graceful stop timeout 30s.
- Admin credentials: `/home/ahmad/.config/kawal-dashboard/admin-credentials.txt`
  with mode 600, email `admin@hiiamanop.my.id` and a server-generated password.
  The password never appears in repository files or logs.

Binding to the Tailscale address is deliberate. The existing `telaah-tunnel`
container runs inside the `telaah-pod` network namespace. Verified from inside
that pod, `http://100.89.13.81:4000` connects to the dashboard, while loopback
`127.0.0.1:3000` only reaches Telaah. The host does not expose port 4000 on the
LAN interface.

Trusted proxies in `src/app.rs` are `127.0.0.1` and `100.89.13.81`. Cloudflare
requests arrive with source `100.89.13.81`, the public host, and
`X-Forwarded-Proto: https`. Laravel Rust rejects other hosts with 400 in
production.

## Cloudflare ingress

The existing remotely managed tunnel, still used by Telaah, now has a published
application route for `kawal.hiiamanop.my.id` pointing to
`http://100.89.13.81:4000`. No Telaah hostname or DNS record was changed, and
`telaah-tunnel`, `telaah-pod`, and ports 3000/8001 remain untouched. TLS
terminates at Cloudflare.

## Deploy procedure

From the local macOS machine:

```bash
rsync -az --delete --exclude target --exclude node_modules --exclude .git \
  --exclude .env --exclude '.env.*' --exclude 'storage/app/*.sqlite*' \
  -e "ssh -i /Users/ahmad/.ssh/markisha_deploy -o BatchMode=yes" \
  /Users/ahmad/Projects/kawal-dashboard/ \
  webos:/home/ahmad/workspace/kawal-dashboard/
```

On `webos`:

```bash
cd ~/workspace/kawal-dashboard
cargo build --release
rm -rf public/build && npm run build
./target/release/kawal-dashboard migrate --force
./target/release/kawal-dashboard db:seed --force
systemctl --user restart kawal-dashboard.service
```

Rebuilding `public/build` from scratch matters. A stale manifest earlier missed
page entries and logged Vite "entry not found" warnings. Confirm the manifest
contains `resources/js/app.tsx`, `resources/js/pages/CityBoard.tsx`,
`resources/js/pages/Login.tsx`, `resources/js/pages/Error.tsx`, and the icon
component chunk, and that `/fonts/*.woff2` assets are served.

Seeding is idempotent for Bandung agencies, mappings, SLA policies, and the
admin user. To seed or rotate the admin, export `KAWAL_ADMIN_EMAIL` and
`KAWAL_ADMIN_PASSWORD` for the command only. `first_or_create` does not update
an existing user's password.

## Verification performed

- `cargo test` passed 15 tests. `npm run types:check` and `npm run build` passed.
- Public smoke test:
  `./docs/dashboard/smoke-test.sh https://kawal.hiiamanop.my.id` returned
  `SMOKE_OK`, covering `/up`, `/api/version`, the Bandung board HTML, the
  Bandung dashboard JSON API, and Telaah `/api/health/live`.
- Headless Chrome against the public URL verified:
  - initial board render, 11 dinas options in the filter popover, 13 category
    options, Papan/Backlog/Laporan tabs, reports metrics/cards, settings modal,
    add-ticket modal, and risk options;
  - mobile width 390px with `scrollWidth == 390` and a visible topbar Pulse
    button;
  - login with the seeded city admin and visible account name in the topbar;
  - dinas and category filter selection with reset;
  - saved view creation, localStorage persist across reload, application,
    removal, and reset;
  - comfortable/compact density apply and reset, and Pulse collapse/expand;
  - card selection showing the bulk bar and bulk status update clearing
    selection with a server toast;
  - drawer checklist add and completion toggle, reference add and confirm
    delete, and internal comment add;
  - drawer status transitions to in_progress and back to resolved, agency
    reassignment to DSDABM and back to DLH with mandatory reasons, and final
    resolved status;
  - logout returning to the login page;
  - zero runtime exceptions or console errors.
- Resulting database state for `KWL-BAN-0001`: status resolved, agency DLH,
  checklist 1/1 done, two internal comments, zero added references, and 16
  audit events from creation through verification actions.
- Service restart was verified with `systemctl --user restart
  kawal-dashboard.service`. Unit is enabled with lingering active for `ahmad`,
  so it starts at boot.
- Telaah checks after deployment: `https://telaah.hiiamanop.my.id/api/health/live`
  returned 200 and Telaah containers remained running.
- Backup and restore: `kawal-dashboard-backup` created
  `~/kawal-dashboard-backups/kawal-dashboard-20261217-182614.sqlite` (mode 600,
  directory 700). Restoring that file to a temporary SQLite URL and starting a
  temporary release server on port 4099 returned `KWL-BAN-0001` as resolved for
  agency DLH. Temporary files and process were removed after the check.

## Backup and monitoring

- Script: `/home/ahmad/.local/bin/kawal-dashboard-backup` uses the Python
  sqlite3 online backup API, writes `~/kawal-dashboard-backups/kawal-dashboard-<stamp>.sqlite`
  with mode 600, and keeps the newest 14 files.
- Timer: `kawal-dashboard-backup.timer` runs daily at 03:30 WIB with
  `Persistent=true` and a randomized delay up to 300 seconds.
- Logs: `journalctl --user -u kawal-dashboard -f`. The service logs request IDs,
  method, path, route, and warnings to stderr. Secrets and password hashes are
  not logged or serialized.
- Status: `systemctl --user status kawal-dashboard.service` and
  `systemctl --user list-timers kawal-dashboard-backup.timer`.
- Process supervision: systemd restarts the service after crashes. No external
  uptime monitor or alerting integration is configured yet.

## Smoke test

Run from the repository checkout:

```bash
./docs/dashboard/smoke-test.sh https://kawal.hiiamanop.my.id
```

The script checks `/up`, `/api/version`, the Bandung board HTML, the Bandung
dashboard JSON API, and Telaah health.

For the deployed origin over SSH:

```bash
ssh -i ~/.ssh/markisha_deploy -o BatchMode=yes webos \
  'KAWAL_HOST_HEADER=kawal.hiiamanop.my.id bash -s http://100.89.13.81:4000' \
  < docs/dashboard/smoke-test.sh
```

## Rollback procedure

1. Disable and stop the dashboard service and backup timer:

   ```bash
   systemctl --user disable --now kawal-dashboard.service
   systemctl --user disable --now kawal-dashboard-backup.timer
   ```

2. In Cloudflare Zero Trust, remove the `kawal.hiiamanop.my.id` public hostname
   from the tunnel. Leave Telaah hostnames and DNS records untouched.
3. The database and backups remain under `/home/ahmad/workspace/kawal-dashboard`
   and `~/kawal-dashboard-backups`. Remove the app directory only after a backup
   is secured elsewhere.

To restore the database from a backup:

```bash
systemctl --user stop kawal-dashboard.service
cd ~/workspace/kawal-dashboard
python3 - <<'PY'
import shutil, pathlib
backup = sorted(pathlib.Path.home().joinpath("kawal-dashboard-backups").glob("kawal-dashboard-*.sqlite"))[-1]
shutil.copy2(backup, "storage/app/database.sqlite")
for suffix in ("-wal", "-shm"):
    pathlib.Path("storage/app/database.sqlite" + suffix).unlink(missing_ok=True)
print("Restored", backup)
PY
systemctl --user start kawal-dashboard.service
```

## Known limitations

- SQLite is a single-file database for a single application instance. Run only
  one dashboard process against the database.
- No real government or external dispatch integration exists. Status changes,
  checklist items, references, and comments stay inside the dashboard audit
  trail. No outbound messages are sent to citizens.
- Public visitors can read the board and JSON dashboard API. Mutations require
  a signed-in city admin or agency operator.
- The public hostname is configured on the `kawal` subdomain; the apex
  `hiiamanop.my.id` is not routed to the dashboard.
- Sprint-specific reference features (closing sprints, velocity, story points,
  burn-down over sprint days) and per-user assignment are omitted. File uploads
  are replaced by labeled external references. Priority and category are
  routing-derived and not editable after ticket creation.
