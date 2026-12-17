# Laravel Rust Dashboard Setup on webos (2026-12-17)

Status: P5.1 scaffold and toolchain complete on `webos`. The application is not
yet deployed as a live service or attached to a public domain.

## Server toolchain

- Host: `webos`, Fedora 45 x86_64, user `ahmad`.
- Application path: `/home/ahmad/workspace/kawal-dashboard`.
- Laravel CLI: `0.5.5`, installed with `curl -fsSL https://laravel.com/install.sh | sh`
  to `~/.laravel/bin/laravel`.
- Rust: `rustc 1.100.0`, `cargo 1.100.0` (Laravel Rust requires Rust 1.99+).
- Node: `v26.13.1`, npm `11.20.0`.
- Git: `2.56.1`.
- Laravel Rust crate: `laravel-rust 0.4.0`, application library `app`.
- Frontend scaffold: Inertia + React + TypeScript + Tailwind + Vite Plus.

## Scaffold and database

The application was created with:

```bash
cd /home/ahmad/workspace/kawal-dashboard
~/.laravel/bin/laravel new kawal-dashboard --rust
```

The generated PostgreSQL default was switched to SQLite following the
Laravel-Rust installation documentation:

- `Cargo.toml`: `database-postgres` replaced with `database-sqlite`.
- `.env` and `.env.example`:
  `DB_CONNECTION=sqlite` and
  `DATABASE_URL=sqlite://storage/app/database.sqlite?mode=rwc&journal_mode=wal&synchronous=normal`.
- Database file: `storage/app/database.sqlite`.

Initial migrations created the users, sessions, cache, and jobs tables:

```bash
~/.laravel/bin/laravel migrate
```

## Verification

- Four initial migrations ran successfully.
- `cargo test` passed both scaffold feature tests.
- `npm run types:check` passed.
- `npm run build` produced Vite assets including `public/build/manifest.json`.
- Local binary `target/debug/kawal-dashboard` served:
  - `GET /up` -> HTTP 200
  - `GET /api/version` -> HTTP 200 with `{"laravel":"0.4.0"}`
  - `GET /` -> HTTP 200 with rendered Inertia HTML

## Rollback notes

No live service, reverse proxy, or public domain entry was created in P5.1.
Rollback is limited to stopping any local binary process and removing
`/home/ahmad/workspace/kawal-dashboard`; the Laravel CLI and Rust/Node
toolchains are user-level installations under `/home/ahmad`.
