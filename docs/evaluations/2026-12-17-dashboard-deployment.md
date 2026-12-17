# KAWAL Dashboard Deployment and Runbook (2026-12-17)

Status: the Laravel Rust dashboard is deployed and running as a managed service
on `webos` at `http://100.89.13.81:4000` with full origin verification and
verified backup/restore. Public HTTPS at `https://hiiamanop.my.id` is pending a
Cloudflare tunnel public-hostname entry, which requires access to the Cloudflare
Zero Trust dashboard. As of this writing `https://hiiamanop.my.id/up` returns
Cloudflare HTTP 530 (error 1033) because the existing tunnel's remote ingress
configuration has no apex hostname rule.

## Runtime layout

- Host: `webos`, Fedora 45, user `ahmad`.
- Source mirror: `/Users/ahmad/Projects/kawal-dashboard` (local Git repository).
- Server application directory: `/home/ahmad/workspace/kawal-dashboard`.
- Release binary: `target/release/kawal-dashboard` (Laravel Rust 0.4, `rustc 1.100.0`).
- Frontend assets: `public/build/` built by `npm run build` with Node `v26.13.1`.
- Database: SQLite at `storage/app/database.sqlite` with WAL and normal sync.
- Bind address: `100.89.13.81:4000` (Tailscale interface only, not LAN or loopback).
- Production environment file: `/home/ahmad/workspace/kawal-dashboard/.env`
  with mode 600. It sets `APP_ENV=production`, `APP_DEBUG=false`,
  `APP_URL=https://hiiamanop.my.id`, `SERVER_HOST=100.89.13.81`,
  `SERVER_PORT=4000`, `LOG_CHANNEL=stderr`, and `SESSION_SECURE_COOKIE=true`.
- Systemd user unit: `/home/ahmad/.config/systemd/user/kawal-dashboard.service`,
  enabled with `Restart=always`, `RestartSec=3`, and graceful stop timeout 30s.
- Admin credentials: `/home/ahmad/.config/kawal-dashboard/admin-credentials.txt`
  with mode 600, email `admin@hiiamanop.my.id` and a server-generated password.
  The password never appears in repository files or logs.

Binding to the Tailscale address is deliberate. The existing `telaah-tunnel`
container runs inside the `telaah-pod` network namespace. Verified from inside
that pod, `http://100.89.13.81:4000` connects to the dashboard, while loopback
`127.0.0.1:3000` only reaches Telaah. The host firewall does not expose port 4000
on the LAN interface.

Trusted proxies in `src/app.rs` are `127.0.0.1` and `100.89.13.81`. Cloudflare
requests arrive with source `100.89.13.81`, `Host: hiiamanop.my.id`, and
`X-Forwarded-Proto: https`. Laravel Rust rejects other hosts with 400 in
production.

## Cloudflare ingress step

The existing tunnel is remotely managed through `TUNNEL_TOKEN` in the Telaah
environment. Its runtime ingress contains `telaah.hiiamanop.my.id` and several
other hostnames, with no rule for `hiiamanop.my.id`. Add the dashboard without
editing or removing existing Telaah rules:

1. Open Cloudflare Zero Trust, then Networks, then Tunnels.
2. Open the existing tunnel used by Telaah and add a public hostname.
3. Hostname: `hiiamanop.my.id` (optionally add `www.hiiamanop.my.id` as a
   second public hostname).
4. Service type: HTTP, URL: `100.89.13.81:4000`.
5. Save and confirm the DNS record points to the tunnel, then run the smoke
   test below.

No change to `telaah-tunnel`, `telaah-pod`, Telaah ports 3000/8001, or Telaah
DNS records is required. TLS terminates at Cloudflare, matching Telaah.

## Deploy procedure

From the local macOS machine:

```bash
rsync -az --exclude target --exclude node_modules --exclude .git --exclude .env \
  --exclude 'storage/app/*.sqlite*' --exclude '.env.*' \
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
the `CityBoard.tsx` and `Login.tsx` entries and logged Vite "entry not found"
warnings. Confirm the manifest contains:

```bash
python3 -c 'import json; print(sorted(json.load(open("public/build/manifest.json"))))'
```

Expected keys include `resources/js/pages/CityBoard.tsx`,
`resources/js/pages/Login.tsx`, `resources/js/pages/Error.tsx`, and
`resources/js/app.tsx`.

Seeding is idempotent for Bandung agencies, mappings, SLA policies, and the
admin user. To seed or rotate the admin, export `KAWAL_ADMIN_EMAIL` and
`KAWAL_ADMIN_PASSWORD` for the command only. Note that `first_or_create` does
not update an existing user's password.

## Verification performed

- `cargo test` on the release tree passed 12 tests. `npm run types:check` and
  `npm run build` passed.
- Origin checks on `100.89.13.81:4000` with `Host: hiiamanop.my.id`:
  `/up`, `/api/version`, `/cities/bandung`, and `/login` returned 200. A wrong
  Host header returns 400 on the board route. Static assets referenced by the
  Inertia HTML returned 200 and timestamps after the final rebuild show no Vite
  manifest warnings.
- End-to-end live origin scenario through simulated Cloudflare headers
  (`X-Forwarded-Proto: https`, `X-Forwarded-For`):
  - Guest `GET /cities/bandung` returned 200 with `CityBoard` data.
  - Guest `POST /cities/bandung/tickets` redirected to
    `https://hiiamanop.my.id/login` with no ticket created.
  - Admin login succeeded and rendered the authenticated board.
  - Ticket intake created `KWL-BAN-0001` with mode `execute`, status `assigned`,
    agency DSDABM, and SLA due timestamp. A duplicate submit with the same
    idempotency key returned the same single ticket.
  - Reassignment to DLH with reason, status change to `in_progress`, status
    change to `resolved`, and an internal comment all succeeded.
  - SQLite audit trail contained five events (`ticket.created`,
    `ticket.reassigned`, two `ticket.status_changed`, `ticket.commented`) and
    one internal comment. First response and resolution timestamps were set.
- Cross-city isolation and role boundaries are covered by Rust tests in
  `tests/ticketing.rs` and `tests/dashboard.rs` (foreign-city ticket returns 404;
  operator role boundaries; viewer cannot manage).
- Service restart was verified with `systemctl --user restart
  kawal-dashboard.service`. Unit is enabled with lingering active for `ahmad`,
  so it starts at boot.
- Telaah checks after deployment: `telaah.hiiamanop.my.id/api/health/live`
  returned 200 and Telaah containers remained running.
- Backup and restore: `kawal-dashboard-backup` created
  `~/kawal-dashboard-backups/kawal-dashboard-20261217-163555.sqlite` (mode 600,
  directory 700). Restoring that file to a temporary SQLite URL and starting a
  temporary release server on port 4099 returned `KWL-BAN-0001` as resolved
  with one total ticket. Temporary files and process were removed after the
  check.

Remaining verification after the Cloudflare hostname is added: public HTTPS
DNS/TLS check, real browser render pass, and smoke test against
`https://hiiamanop.my.id`.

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
./docs/dashboard/smoke-test.sh https://hiiamanop.my.id
```

While the public hostname is not yet routed, run the origin smoke test on
`webos` through SSH (port 4000 is not reachable directly from the Mac over the
tailnet):

```bash
ssh -i ~/.ssh/markisha_deploy -o BatchMode=yes webos \
  'KAWAL_HOST_HEADER=hiiamanop.my.id bash -s http://100.89.13.81:4000' \
  < docs/dashboard/smoke-test.sh
```

The script checks `/up`, `/api/version`, the Bandung board HTML, the Bandung
dashboard JSON API, and Telaah health when targeting the public HTTPS domain.

## Rollback procedure

1. Disable and stop the dashboard service and backup timer:

   ```bash
   systemctl --user disable --now kawal-dashboard.service
   systemctl --user disable --now kawal-dashboard-backup.timer
   ```

2. In Cloudflare Zero Trust, remove the `hiiamanop.my.id` public hostname from
   the tunnel. Leave the Telaah hostname and DNS records untouched.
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
- No real government or external dispatch integration exists. Status changes
  and comments stay inside the dashboard audit trail. No outbound messages are
  sent to citizens.
- Public visitors can read the board and JSON dashboard API. Mutations require
  a signed-in city admin or agency operator.
- Per-user assignee assignment, attachment upload/download, and a historical
  completion trend chart are deferred.
- The public hostname route is the only unfinished deployment step.
