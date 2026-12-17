# KAWAL Dashboard Implementation (2026-12-17)

This document records the Phase 5 domain, workflow, HTTP, and UI work for the
city operations dashboard. Deployment and live verification live in
`docs/evaluations/2026-12-17-dashboard-deployment.md`.

## Stack and structure

The dashboard is one Laravel Rust application at `/Users/ahmad/Projects/kawal-dashboard`
and on `webos` at `/home/ahmad/workspace/kawal-dashboard`. It uses Laravel Rust
0.4 with Axum/Tokio, SQLite through `database-sqlite`, Inertia, React, TypeScript,
and Vite Plus. There is no separate PHP service.

The interface is a direct port of the `kawal-sprint-board.html` reference
design system and interaction model, adapted to city complaint operations. Its
tokens, layout classes, component CSS, and self-hosted Sora, Inter, and
JetBrains Mono fonts come from that reference. The only reference features
omitted are those tied to software sprints or unavailable data, listed under
known limitations.

Main application areas:

- `src/actions/routing.rs` holds the deterministic Rust routing contract.
- `src/actions/tickets.rs` implements ticket creation, idempotency, SLA due
  dates, reassignment, status changes, comments, checklist items, references,
  role checks, and audit events.
- `src/models/` holds `Jurisdiction`, `Agency`, `AgencyCategory`, `SlaPolicy`,
  `Ticket`, `TicketEvent`, `TicketComment`, `TicketChecklistItem`,
  `TicketAttachment`, and the role and enum types.
- `database/migrations/2026_12_17_100000` through `2026_12_17_100009` add the
  dashboard tables and user dashboard fields.
- `database/seeders/dashboard.rs` seeds Kota Bandung with 11 municipal agencies,
  12 category mappings, and four SLA policies.
- `src/http/handlers/` holds the Inertia board, login/logout, ticket mutation,
  checklist, reference, bulk-action, and JSON API handlers.
- `resources/css/kawal-reference.css` is the reference design system stylesheet.
  `resources/css/app.css` imports it, declares local font faces, and adds only
  city-specific layers and small state classes.
- `resources/js/pages/CityBoard.tsx` is the workspace shell. Components under
  `resources/js/components/` split the board, backlog, reports, drawer, modals,
  icons, and shared primitives. Reference metadata and helpers live in
  `resources/js/lib/city.ts`.
- `public/fonts/` holds the extracted reference fonts.
- `public/images/kawal-logo.png` and `public/images/kawal-shield.png` are the
  cropped Kawal Civic Shield logo used in the topbar, footer, and login card.
  Favicon assets are `public/favicon.ico` and `public/images/kawal-favicon.ico`
  (multi-size 16/32/48 ICO), `favicon-16x16.png`, `favicon-32x32.png`,
  `favicon-48x48.png`, `apple-touch-icon.png`, and `android-chrome-192x192.png`.
  The `<head>` links versioned paths under `/images/` so browsers do not reuse
  the old Laravel favicon from cache.

## Data model and isolation

Every agency, agency-category mapping, SLA policy, ticket, checklist item,
comment, event, and reference is tied to a ticket inside one jurisdiction.
Routes bind a jurisdiction by slug and ticket routes use scoped model binding
under `/cities/{jurisdiction}/tickets/{ticket}`, so a ticket from another city
returns 404 instead of leaking or mutating. The board query, API summary,
events, comments, checklist items, and references all filter by the selected
jurisdiction's ticket IDs.

Roles are `city_admin`, `agency_operator`, and `viewer`:

- `city_admin` can create tickets and manage every ticket inside their own city,
  including reassignment and bulk reassignment.
- `agency_operator` can manage tickets assigned to their own agency inside their
  city.
- `viewer` can read the board but cannot mutate tickets.
- Guests can read the public city board and JSON dashboard API, while all
  mutations and logout require a session.

SLA policies are Low 24h/72h, Normal 8h/48h, High 2h/24h, and Urgent 1h/8h for
response/resolution.

## Deterministic routing

`route()` in `src/actions/routing.rs` evaluates explicit policy gates in a fixed
order and records a `kawal-rust-routing-v1` trace with category, risk,
jurisdiction, target agency, policy flags, and reason code:

1. Non-complaint source intent becomes `REJECT_IGNORE` with status `rejected`,
   no agency, and reason `OUT_OF_SCOPE_OR_NON_COMPLAINT`.
2. Prohibited or out-of-policy input becomes `ESCALATE_TO_HUMAN` with status
   `escalated` and reason `POLICY_OR_SCOPE_RESTRICTED`.
3. Unresolved conflict becomes `ESCALATE_TO_HUMAN` with reason
   `UNRESOLVED_CONFLICT`.
4. Missing location becomes `REQUEST_CLARIFICATION` with status
   `waiting_clarification` and reason `MANDATORY_LOCATION_MISSING`.
5. Missing authority route becomes `ESCALATE_TO_HUMAN` with reason
   `AUTHORITY_ROUTE_MISSING`.
6. A complaint that passes every gate becomes `EXECUTE` with status `assigned`,
   the resolved agency, an SLA due timestamp, and reason
   `EVIDENCE_ROUTE_POLICY_READY`.

`create_ticket()` is idempotent on `idempotency_key`. It writes a
`ticket.created` event for every outcome, including clarification, escalation,
and rejection records, and never dispatches to an external system.

## HTTP surface

Web routes in `src/routes/web.rs`:

- `GET /` redirects to the first city board.
- `GET /login` and `POST /login` handle session login with throttling.
- `POST /logout` requires authentication.
- `GET /cities/{jurisdiction}` renders the `CityBoard` Inertia page with
  agencies, mappings, tickets, events, comments, checklist items, references,
  and SLA policies.
- Authenticated mutations: `POST /cities/{jurisdiction}/tickets`,
  `PATCH .../tickets/{ticket}/status`, `PATCH .../tickets/{ticket}/agency`, and
  `POST .../tickets/{ticket}/comments`.
- Checklist: `POST .../tickets/{ticket}/checklist`,
  `PATCH .../checklist/{ticket_checklist_item}`, and
  `DELETE .../checklist/{ticket_checklist_item}`.
- References: `POST .../tickets/{ticket}/references` and
  `DELETE .../references/{ticket_attachment}`.
- Bulk actions: `POST .../tickets/bulk/status` and
  `POST .../tickets/bulk/agency`.

API routes in `src/routes/api.rs` remain `GET /api/version` and
`GET /api/cities/{jurisdiction}/dashboard`.

Requests behind the Cloudflare tunnel are trusted only from `127.0.0.1` and
`100.89.13.81`, so forwarded scheme and IP headers are honored for HTTPS URL
generation and secure session cookies.

## City board interface

The React interface follows the reference layout and interaction grammar:

- Top bar with the KAWAL mark, breadcrumb, city chip, agency avatar stack,
  live sync state, reload button, mobile Pulse toggle, account control, and
  primary add-ticket button.
- Page heading with operational date, city title, description, and completion
  meter pips.
- Filter bar with multi-select dinas popover, single-select category and status
  popovers, reset button, search box with clear control, and `/` plus Cmd/Ctrl+K
  shortcuts.
- Quick view pills (Semua, Belum selesai, Perlu tindakan, Overdue SLA), saved
  view chips with delete buttons, and a save-view modal that rejects duplicate
  or invalid names.
- View tabs Papan, Backlog, and Laporan with arrow-key tab navigation.
- Board toolbar with grouping select (Dinas, Prioritas, Kategori) and Atur
  papan settings.
- Papan combines a three-column routed-work Kanban board with two row tables
  below it. Kanban columns are Backlog (status assigned, already routed and
  assigned to a dinas but not started), Diproses (status in_progress, moved by
  the dinas when work begins), and Selesai (resolved or closed, moved by the
  dinas when finished). Lanes group by dinas, priority, or category and can
  collapse. Dragging across columns performs the corresponding status update.
- Below the board, two full-width tables use the Backlog tab row layout with
  status chips. Perlu tindakan holds ambiguous or unassigned tickets that need
  human escalation to decide which dinas handles them (currently 4 waiting
  clarification or escalated tickets) with a Tindak lanjuti action opening the
  drawer. Ditolak holds rejected non-complaints (22) with a Lihat detail
  action. Neither group appears as a Kanban column or card, and the label
  Belum ditugaskan is not shown on the board.
- Rejected records are kept out of Selesai, completion metrics, workload, and
  attention queues. Completion counts valid tickets only.
- Kanban lane cells retain a five-card display limit with internal vertical
  scrolling for larger cells; current routed cells hold at most two cards. The
  row tables list every matching row like the Backlog tab.
- Cards showing category mark and label, public code, title, priority, SLA
  countdown bar, attention flags, agency avatar, and SLA pill. Card visibility
  of label, priority, progress, agency, and SLA info is configurable.
- Native drag and drop between status columns, agency lane drops opening a
  mandatory-reason reassignment modal, Alt+Left/Right keyboard status moves,
  and Enter/Space to open details.
- Board settings modal with comfortable/compact density, card content toggles,
  and per-column WIP limits with over-limit warnings.
- Ticket drawer with detail grid, description context, routing reason and
  expandable trace, checklist ("Langkah penanganan"), source link and added
  references, attention panel with quick action, status form, mandatory-reason
  reassignment form, internal comments, and activity timeline.
- Add-ticket modal with title counter, description, category, source intent,
  location, reporter, source URL, four-option risk segmented control, policy
  checkboxes, per-field errors, and idempotency key.
- Backlog view with Terbuka and Selesai groups, draggable rows between groups,
  row-level complete/reopen buttons, checklist progress, SLA, and selection
  checkboxes.
- Reports view with completion, open-ticket, and overdue metrics, a seven-day
  intake/completion bar chart, status composition bar, and agency workload bars.
- Bulk action bar for moving selected tickets to a status or reassigning them
  to another dinas with a shared reason.
- City pulse sidebar with completion meter, group counts, workload per dinas,
  attention queue, live state, collapse rail, and mobile overlay scrim. The
  Beban dinas list shows at most six rows and scrolls vertically inside the
  list when more dinas exist, with a short "menampilkan 6 dari N dinas" hint.
- Fixed footer pinned to the bottom of the workspace viewport with keyboard
  hints, page date, toast notifications, and confirm dialogs for destructive
  checklist and reference deletes.
- Optional `source_channel` intake field for imported source threads; default
  remains `web`. The 30-thread dashboard rehearsal is recorded in
  `docs/evaluations/2026-12-17-dashboard-thread-import.md`.

## Verification

From `/home/ahmad/workspace/kawal-dashboard` on `webos`:

- `cargo test` passed 15 tests: 7 ticketing domain tests, 3 dashboard/HTTP
  tests, 3 collaboration tests (checklist, references, bulk actions, props), 1
  API test, and 1 root redirect test. The Python dashboard import script has 3
  additional passing unit tests.
- `npm run types:check` passed with no TypeScript errors.
- `npm run build` produced `public/build/manifest.json` with entries for app,
  CityBoard, Login, Error, and KawalIcons chunks.
- Headless Chrome against `https://kawal.hiiamanop.my.id/cities/bandung`
  verified rendering, popovers, tabs, reports, drawer, modals, mobile layout
  without horizontal overflow, login, checklist add/toggle, reference
  add/confirm-delete, comments, dinas/category filters, saved view persist and
  reload, settings density, Pulse collapse, bulk status update, drawer status
  transitions, reassignment round trip, and logout with zero console errors.
- Screenshots and interaction results are summarized in the deployment
  evaluation document.

## Known limitations and intentionally omitted reference features

- Sprint lifecycle features (closing a sprint, sprint history, velocity, story
  points, and burndown over sprint days) are omitted because city operations has
  no sprint domain. Reports use ticket dates, status counts, SLA, and agency
  workload instead.
- Per-user assignee, avatars, and member assignment are omitted. The responsible
  unit is the municipal agency, and workload is reported per dinas.
- Reassigning a ticket changes the handling agency; the intake category, risk,
  and resulting routing priority are not editable after creation. Dragging
  between priority or category lanes therefore does not mutate those fields.
  Dragging to another agency lane opens the mandatory-reason reassignment modal.
- File upload is not implemented. "Tautan & referensi" stores labeled external
  URLs in `ticket_attachments` plus the original source URL.
- Ticket deletion is not offered because complaint records must remain
  auditable. Bulk actions cover status and agency changes only.
