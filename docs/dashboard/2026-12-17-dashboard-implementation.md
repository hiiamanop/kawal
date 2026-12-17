# KAWAL Dashboard Implementation (2026-12-17)

This document records the Phase 5 domain, workflow, HTTP, and UI work for the
city operations dashboard. Deployment and live verification live in
`docs/evaluations/2026-12-17-dashboard-deployment.md`.

## Stack and structure

The dashboard is one Laravel Rust application at `/Users/ahmad/Projects/kawal-dashboard`
and on `webos` at `/home/ahmad/workspace/kawal-dashboard`. It uses Laravel Rust
0.4 with Axum/Tokio, SQLite through `database-sqlite`, Inertia, React, TypeScript,
Tailwind CSS, and Vite Plus. There is no separate PHP service.

Main application areas:

- `src/actions/routing.rs` holds the deterministic Rust routing contract.
- `src/actions/tickets.rs` implements ticket creation, idempotency, SLA due dates,
  reassignment, status changes, comments, and role checks.
- `src/models/` holds `Jurisdiction`, `Agency`, `AgencyCategory`, `SlaPolicy`,
  `Ticket`, `TicketEvent`, `TicketComment`, `TicketAttachment`, and the role and
  enum types.
- `database/migrations/2026_12_17_100000` through `2026_12_17_100008` add the
  dashboard tables and user dashboard fields.
- `database/seeders/dashboard.rs` seeds Kota Bandung with 11 municipal agencies,
  12 category mappings, and four SLA policies.
- `src/http/handlers/` holds the Inertia board, login/logout, ticket mutation,
  and JSON API handlers.
- `resources/js/pages/CityBoard.tsx`, `Login.tsx`, and `resources/css/app.css`
  implement the city operations UI.

## Data model and isolation

Every agency, agency-category mapping, SLA policy, and ticket carries a
`jurisdiction_id`. Routes bind a jurisdiction by slug and ticket routes use
scoped model binding under `/cities/{jurisdiction}/tickets/{ticket}`, so a ticket
from another city returns 404 instead of leaking or mutating. The board query,
API summary, events, and comments all filter by the selected jurisdiction's
ticket IDs.

Roles are `city_admin`, `agency_operator`, and `viewer`:

- `city_admin` can create tickets and manage every ticket inside their own city.
- `agency_operator` can manage tickets assigned to their own agency inside their
  city.
- `viewer` can read the board but cannot mutate tickets.
- Guests can read the public city board and JSON dashboard API, while all
  mutations and logout require a session.

The seeded Bandung directory maps each KAWAL category to one dinas. Examples
include Jalan and Drainase & Banjir to DSDABM, Sampah to DLH, Air Bersih to
Tirtawening, Ketertiban Umum to Satpol PP, and Kebakaran & Rescue to Diskar PB.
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

`create_ticket()` is idempotent on `(jurisdiction_id, idempotency_key)`. It
writes a `ticket.created` event for every outcome, including clarification,
escalation, and rejection records, and never dispatches to an external system.
`reassign_ticket()` requires a reason, updates the agency, resets status to
`assigned`, and records `ticket.reassigned` with the old and new agency codes.
`update_ticket_status()` records status transitions, stamps first response and
resolution timestamps, and `add_comment()` writes `ticket.commented`. The UI
and JSON API expose the trace and timeline so operators can audit every step.

## HTTP surface

Web routes in `src/routes/web.rs`:

- `GET /` redirects to the first city board.
- `GET /login` and `POST /login` handle session login with throttling.
- `POST /logout` requires authentication.
- `GET /cities/{jurisdiction}` renders the `CityBoard` Inertia page with
  agencies, mappings, tickets, events, comments, and SLA policies.
- Authenticated mutations: `POST /cities/{jurisdiction}/tickets`,
  `PATCH .../tickets/{ticket}/status`, `PATCH .../tickets/{ticket}/agency`, and
  `POST .../tickets/{ticket}/comments`.

API routes in `src/routes/api.rs`:

- `GET /api/version` reports the Laravel Rust version.
- `GET /api/cities/{jurisdiction}/dashboard` returns jurisdiction, agencies,
  category mappings, tickets, SLA policies, and summary counts for that city.

Requests behind the Cloudflare tunnel are trusted only from the host loopback
and tailnet address (`127.0.0.1` and `100.89.13.81`), so forwarded scheme and IP
headers are honored for HTTPS URL generation and secure session cookies.

## City board interface

`CityBoard.tsx` adapts the sprint board reference into a city operations view:

- Top bar with city identity, signed-in role, login/logout controls, and a new
  ticket button.
- Five status lanes: Baru, Ditugaskan, Dikerjakan, Perlu Tindakan (clarification
  and escalation), and Selesai & Ditutup.
- Board grouping by agency, priority, or category, plus agency, priority,
  status, and text search filters.
- Saved views stored in browser localStorage as clickable chips.
- Backlog table sorted by priority and date, and a Reports tab with totals,
  completion rate, agency distribution, and SLA table.
- City Pulse sidebar with total, open, overdue SLA, and action-needed counts,
  completion progress, status breakdown, and agency workload.
- Ticket drawer with source metadata, routing reason and JSON trace, status
  update form, reassignment with mandatory reason, follow-up comments, and
  activity timeline. Escape closes the drawer or modal.
- Intake modal with title, description, category, risk, location, source
  author/URL, source intent, prohibited/conflict flags, and automatic routing.
- Responsive layout below 1100px and 760px, empty states, per-form validation
  messages, and processing button states.

Intentionally deferred for v1: per-user assignee assignment and grouping, file
attachment upload and download (the table exists, the UI does not), and a
historical completion trend chart. The Pulse panel reports current completion
percentage instead.

## Verification

From `/home/ahmad/workspace/kawal-dashboard` on `webos`:

- `cargo test` passed all suites with 12 tests total: 7 ticketing domain tests,
  3 dashboard/HTTP tests, 1 API test, and 1 HTTP smoke test.
- `npm run types:check` passed with no TypeScript errors.
- `npm run build` produced `public/build/manifest.json` with entries for
  `resources/js/app.tsx`, `CityBoard.tsx`, `Login.tsx`, and `Error.tsx`.
- Live origin verification through simulated tunnel headers covered guest read,
  guest mutation rejection, admin login, ticket intake, duplicate suppression,
  reassignment with reason, in-progress and resolved transitions, comment
  creation, and five audit events. Details and evidence are in the deployment
  evaluation document.
- Backup and restore verification on `webos` restored the SQLite backup into a
  temporary database, served the dashboard from it on a temporary port, and
  confirmed ticket `KWL-BAN-0001` returned as resolved.
