# Dashboard Thread Import Test (2026-12-17)

This test fed the 30 reviewed candidate X threads from
`fixtures/x_threads_candidates/` into the live KAWAL dashboard through the real
authenticated intake route. It is a dashboard/presentation rehearsal, not a
change to the thesis evaluation fixtures or pilot results.

## Harness

- Script: `scripts/feed_threads_to_dashboard.py`.
- Labels: `fixtures/x_threads_candidates_labels.json`.
- Target: `https://kawal.hiiamanop.my.id`, jurisdiction `bandung`.
- Dry run is the default. Posting requires `--apply` and admin credentials
  read from `KAWAL_ADMIN_EMAIL` and `KAWAL_ADMIN_PASSWORD` supplied at runtime
  from the server credential file; no secret is stored in the repository.
- Requests use normal login, session cookies, CSRF tokens, and the dashboard
  ticket form. Each thread uses idempotency key `x-thread-<thread_id>`, so a
  rerun does not create duplicate tickets.
- Unit tests: `tests/test_feed_threads_to_dashboard.py` verified payload
  mapping, rejection routing, clarification, escalation, and that the
  30-thread candidate plan never predicts `resolved`. All 3 tests passed.

## Mapping from thread to ticket

- Title and description come from the thread root post, normalized and bounded
  to dashboard limits. Source author, thread URL, and `source_channel=x` are
  recorded.
- Category, risk, and source intent come from the owner-reviewed labels.
- Location text is filled only for reviewed `EXECUTE` complaints with specific
  locations. Missing or vague locations are left empty so dashboard routing
  requests clarification.
- The one reviewed `ESCALATE_TO_HUMAN` case (high-risk health complaint with
  no facility location) is sent with the dashboard policy-restricted flag so
  the current deterministic dashboard routing gate produces escalation to a
  human operator. This is an adapter mapping to the dashboard's existing
  policy gates, recorded in the ticket's routing trace.
- Non-complaint source intents remain non-complaints, so dashboard routing
  records them as `rejected` instead of presenting them as active complaints
  or completed work.

## Import result

The script reported `applied: true`, `posted_requests: 30`,
`imported_tickets: 30`, and no missing idempotency keys.

| Dashboard status | Count |
|---|---:|
| `assigned` | 4 |
| `waiting_clarification` | 3 |
| `escalated` | 1 |
| `rejected` | 22 |
| `resolved` | 0 |

No imported thread went to `Selesai`. The only resolved ticket on the city
board remains the earlier verification ticket `KWL-BAN-0001`, which needed a
resolved example for the workflow test.

## Board adjustments made for this test

- Papan uses a three-column routed-work Kanban board. Routed tickets assigned
  to a dinas start in Backlog; dragging a card to Diproses sets in_progress,
  and dragging to Selesai sets resolved. Lanes group assigned work by dinas,
  priority, or category.
- Two full-width backlog-style tables sit below the board. Perlu tindakan
  contains only ambiguous or unassigned tickets that need human escalation to
  decide the handling dinas (currently 4 waiting clarification or escalated
  tickets), with status chips and a Tindak lanjuti action opening the drawer.
  Ditolak contains the 22 rejected non-complaints with a Lihat detail action.
  Neither group is a Kanban column, and the label Belum ditugaskan is not
  shown on the board.
- Rejected non-complaints remain excluded from completion metrics, workload,
  and attention queues. Resolved and closed tickets remain in Selesai.
- Kanban lane cells retain the five-card display limit with internal vertical
  scrolling when a cell has more cards. Current Kanban cells hold at most two
  cards; the row tables list all matching rows like the Backlog tab.
- Made the workspace footer fixed to the bottom of the viewport across content
  heights, with content, bulk bar, and toast spacing adjusted so nothing stays
  hidden behind it.

## Browser verification

Headless Chrome at 1440x1100 on the public URL reported:

- Kanban columns and counts: Backlog 4, Diproses 0, Selesai 1. Lanes DSDABM
  (2 in Backlog), DLH (1 in Selesai), and DINSOS (2 in Backlog).
- Perlu tindakan table: 4 rows, meta `4 tiket · ambigu atau perlu diputuskan
  dinasnya`, statuses `Eskalasi` and `Menunggu Klarifikasi`, action `Tindak
  lanjuti`. Ditolak table: 22 rows, meta `22 tiket · 22 non-aduan`, status
  `Ditolak`, action `Lihat detail`. No `Belum ditugaskan` text remains in the
  board body.
- Pulse: `1 / 9 tiket`, 11% completion, 8 active, 22 rejected, with mini groups
  Backlog 4, Diproses 0, Perlu tindakan 4, Selesai 1.
- Beban dinas sidebar: 11 agencies total, exactly 8 rows fully visible
  (`maxHeight=403px`, `clientHeight=403`, `scrollHeight=553`,
  `overflow-y:auto`), remaining rows reachable by scrolling, with the hint
  `Menampilkan 8 dari 11 dinas · gulir untuk lainnya`.
- Footer: `position: fixed`, bottom edge equals the 1100px viewport both at
  top and after scrolling to the bottom of the page.
- Zero console errors or runtime exceptions.

## Notes for presentation

- This is a controlled demo import of reviewed threads. The Python thesis
  evidence dataset and frozen manifests are unchanged.
- Users can still add, follow up, reassign, or close these demo tickets through
  the dashboard. Routed assigned tickets start in the Backlog column and move
  to Diproses then Selesai as the dinas updates them. The quick view Perlu
  tindakan and status filter Ditolak narrow the backlog tables when needed.
