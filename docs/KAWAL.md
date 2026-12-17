# KAWAL

## Ringkasan

**KAWAL** adalah singkatan dari **Kerangka Agen untuk Wadah Aduan Layanan**. KAWAL merupakan sistem riset untuk mengubah aduan publik berbahasa Indonesia yang ditemukan melalui Agent-Reach dari kanal media sosial menjadi tiket terstruktur yang dapat diteruskan ke simulator layanan publik.

Fokus riset KAWAL adalah *model-agnostic trust- and policy-aware intelligent orchestration with adaptive computational escalation*. Artinya, KAWAL tidak mengandalkan satu model tunggal sebagai pengambil keputusan. Ia menggabungkan aturan deterministik, model NLP lokal, retrieval, dan model remote secara selektif; lalu memilih tindakan dengan mempertimbangkan kelengkapan bukti, kewenangan, policy, kepercayaan kontekstual, konflik, anggaran, dan latensi.

KAWAL memproses **klaim aduan pelapor**, bukan membuktikan kebenaran peristiwa di dunia nyata. Policy `ALLOW` hanya menyatakan tindakan memenuhi aturan internal sistem; bukan menyatakan laporan pelapor pasti benar.

## Masalah yang Ditangani

Aduan publik di media sosial jarang tertulis sebagai laporan yang lengkap. Sebuah thread dapat memuat post utama, balasan, kutipan, hashtag, tautan, dan media yang saling melengkapi atau saling bertentangan. Sistem otomatis harus mampu:

- membaca dan menyatukan satu thread utuh sebagai konteks aduan yang dapat dianalisis;
- menandai konteks penting seperti hashtag, lokasi, objek, waktu, dan media yang melekat pada thread;
- mengenali aduan, kategori, risiko, lokasi, objek, serta informasi yang masih kurang;
- menemukan unit penerima yang berwenang tanpa mengarang rute;
- meminta klarifikasi singkat bila hanya pelapor yang dapat melengkapi fakta;
- memilih kapan aturan/model lokal sudah cukup dan kapan pemanggilan model remote bernilai;
- mencegah tiket ganda meski terjadi retry, timeout, atau respons eksternal hilang; dan
- menyimpan jejak keputusan yang dapat diperiksa ulang.

Pendekatan LLM end-to-end tidak cukup untuk tujuan ini. Pemanggilan generatif tanpa batas meningkatkan biaya dan latensi, dapat mengarang rute kewenangan, dan dapat mengirim data sensitif ke luar sistem. KAWAL menempatkan model sebagai pekerja dengan tugas terbatas, bukan otoritas yang bebas memilih workflow atau menjalankan side effect.

## Batas Produk P0

P0 adalah lingkup penelitian/tesis yang realistis untuk satu tenant dan satu engineer.

| Area | Batas P0 |
|---|---|
| Kanal | Penemuan sumber publik read-only melalui Agent-Reach (X/Twitter, Facebook, Instagram, Reddit, web) serta fixture replay deterministik. |
| Bahasa | Bahasa Indonesia. |
| Kategori | Jalan, drainase/banjir, sampah, air bersih, administrasi kependudukan, serta kesehatan/BPJS. |
| Wilayah | Direktori uji dengan sedikitnya tiga yurisdiksi fiktif. |
| Modalitas | Teks dan gambar JPEG/PNG/WebP; maksimal 10 MB per gambar dan maksimal tiga gambar per siklus. |
| Eksekusi | Ticket Simulator HTTP, bukan API pemerintah sebenarnya. |
| Inspeksi | CLI/API untuk trace dan simulator; dashboard publik tidak wajib pada P0. |

P0 **tidak** mencakup pembuktian kejadian nyata, sanksi administratif, dispatch darurat, integrasi pemerintah nyata, pengiriman balasan otomatis ke pelapor, audio/video, dokumen multipage, dashboard publik wajib, atau kapasitas produksi nasional.

Aksi otomatis tidak melewati antrean approval pada runtime. `ESCALATE_TO_HUMAN` adalah mode keputusan yang menghentikan eksekusi dan membuat review record lokal untuk ditinjau manusia, tanpa side effect eksternal. Petugas simulator menangani tiket **setelah** tiket dibuat. Peneliti, evaluator, dan policy maintainer bekerja secara offline melalui dataset, evaluasi, serta konfigurasi yang terversi.

## Prinsip Arsitektur

1. **Local-first.** Jalur cepat memakai aturan, database, IndoBERT, NER, dan embedding lokal pada CPU FP32. Model remote dipakai hanya bila ada alasan yang tercatat.
2. **Satu otoritas orkestrasi.** KAWAL Orchestrator adalah satu-satunya komponen yang memilih workflow. Agent hanya menerima input terstruktur dan mengembalikan hasil terstruktur.
3. **Policy sebelum side effect.** Ticket creation, pengiriman klarifikasi, dan egress remote hanya dapat terjadi setelah gate deterministik memberi `ALLOW`.
4. **PostgreSQL sebagai sumber kebenaran.** Pada target P0, Supabase PostgreSQL menyimpan state kanonik. Broker hanya mengantar event; ia tidak menjadi pemilik state kasus.
5. **At-least-once dengan idempotensi.** Inbox/outbox transaksional, optimistic locking, dan idempotency key melindungi dari redelivery, retry, serta timeout.
6. **Keputusan dapat direproduksi.** Snapshot, hash input, versi model, versi policy, parameter, hasil agent, keputusan, dan receipt perintah harus tersimpan.
7. **Kegagalan operasional bukan penolakan semantik.** Gangguan DB, broker, provider, atau policy evaluator menghasilkan status operasional seperti `WAITING_DEPENDENCY`, `BLOCKED`, atau `UNRESOLVED`; bukan keputusan palsu bahwa aduan tidak valid.

## Komponen Target P0

```text
Agent-Reach discovery / Replay fixtures
        |
        v
Thread Context -> Supabase PostgreSQL + bucket Supabase Storage privat -> Outbox -> Redpanda
        |                                                    |
        v                                                    v
Case Snapshot                                        Worker pools
        |                                          (text, NER, retrieval, LLM, VLM)
        |
        v
KAWAL Orchestrator -> Policy Gate -> Tool Gateway -> Ticket Simulator
        |
        v
Decision trace, command receipt, audit lineage
```

### Thread Context

Satu thread adalah unit analisis. Adapter Agent-Reach mengambil thread melalui `agent-reach twitter thread <url-atau-id>` dan membangun `SourceThread` yang memuat post utama, balasan, rujukan kutipan, hashtag, tautan, dan media. Untuk evaluasi deterministik, `ReplayXThreadSource` memuat snapshot thread yang sudah direkam dari fixture.

`SourceThread.context_text()` menyusun post utama terlebih dahulu, lalu seluruh balasan, dan menambahkan istilah hashtag yang sudah dipisah menjadi kata agar dapat dianalisis oleh agen aturan maupun LLM. Thread yang sama juga dapat disimpan sebagai satu `SocialPost` untuk menjalankan harness yang sudah ada. Semua yang dibutuhkan untuk memahami konteks harus sudah ada di dalam thread yang dibaca.

### Intelligence Lokal

Target jalur lokal mencakup:

- **Multi-task IndoBERT:** intent, kategori, risiko, dan kelengkapan;
- **NER:** entitas lokasi, objek, serta waktu dalam format span BIO;
- **Completeness validator:** memeriksa field wajib berdasarkan kategori;
- **Authority resolver:** memvalidasi lokasi/kategori terhadap direktori yurisdiksi terversi;
- **Duplicate retrieval:** mencari kandidat kasus terkait tanpa auto-merge lintas pelapor pada P0.

Aduan panjang tidak boleh dipotong pada 512 token pertama. Rencana P0 memakai chunk 448 token dengan overlap 64 token, mempertahankan source-message ID dan offset evidence. Maksimum awal adalah 32 chunk per pass dan 64.000 karakter per revisi.

### Agent Terbatas Kontrak

Agent tidak mempunyai kredensial broker atau ticket provider dan tidak boleh menerbitkan command kepada agent lain. Polanya adalah:

```text
run(TaskInput) -> AgentResult
```

`TaskInput` membawa referensi snapshot immutable, parameter tugas, data view yang diizinkan, versi model/konfigurasi, deadline, dan budget yang telah direservasi. Runtime wrapper memvalidasi output, mengukur biaya/latensi, menyimpan result, dan menerbitkan event hasil.

## Model Keputusan

Fungsi keputusan KAWAL menerima snapshot kasus, hasil agent, trust, konflik, field wajib, versi policy/directory, budget, dan keadaan operasional. Keluaran utamanya adalah decision record, reason code, rencana eksekusi, state berikutnya, serta command outbox.

Hanya ada lima mode keputusan semantik:

| Mode | Dipilih ketika |
|---|---|
| `EXECUTE` | Field wajib didukung bukti, rute berwenang valid, konflik tidak menghalangi, dan policy mengizinkan aksi. |
| `RE_EVALUATE` | Tugas tambahan diperkirakan memberi nilai informasi positif dalam batas budget/deadline. |
| `REQUEST_CLARIFICATION` | Ada fakta wajib yang hilang/ambigu dan hanya pelapor yang dapat melengkapinya. |
| `ESCALATE_TO_HUMAN` | Risiko tinggi, konflik persisten, atau tidak ada aksi aman yang layak tanpa peninjauan manusia. |
| `REJECT_IGNORE` | Bukti secara konklusif menunjukkan spam, non-complaint, atau out-of-scope. |

`WAITING_DEPENDENCY`, `BLOCKED`, dan `UNRESOLVED` adalah **processing state**, bukan mode keputusan. Contohnya, policy daemon timeout harus memblokir side effect dan menjadwalkan retry; sistem tidak boleh mengubahnya menjadi `REJECT_IGNORE`.

### Empat Level Eskalasi

| Level | Resource | Contoh penggunaan |
|---|---|---|
| L0 | Rules/database | Validasi field, exact reply link, dan directory authority. |
| L1 | IndoBERT, NER, embedding | Pemahaman aduan lokal cepat. |
| L2 | Verifikasi/retrieval lokal tambahan | Konflik lokasi atau kandidat duplicate. |
| L3 | LLM/VLM remote | Ambiguitas semantik material atau bukti visual yang benar-benar dibutuhkan dan diizinkan policy. |

Eskalasi bukan kewajiban menjalankan semua level. KAWAL memilih tugas tambahan berdasarkan *Expected Value of Information* (VOI): manfaat kualitas yang diperkirakan harus lebih besar daripada penalti kesalahan, biaya, latency, bandwidth, dan antrian. Budget harus direservasi di database sebelum task dipanggil.

## Confidence, Trust, Coverage, dan Konflik

KAWAL membedakan empat konsep yang sering tercampur:

- **Model confidence:** probabilitas prediksi pada input saat ini setelah kalibrasi.
- **Contextual trust:** reliabilitas historis agent untuk tugas dan konteks tertentu, dihitung secara konservatif dengan hierarchical Beta posterior shrinkage.
- **Evidence coverage:** sejauh mana field wajib didukung evidence/provenance.
- **Risk:** tingkat urgensi dampak aduan.

Trust bukan penilaian moral pelapor. Ia menilai reliabilitas komponen, misalnya versi NER tertentu untuk kategori jalan dan gaya bahasa tertentu. Confidence tidak boleh dikalikan begitu saja dengan trust lalu disebut probabilitas terkalibrasi.

KAWAL juga menandai konflik bertipe `CLASSIFICATION`, `ENTITY`, `LOCATION`, `RISK`, `EVIDENCE`, `TEXT_IMAGE`, dan `AUTHORITY`. Konflik menghasilkan kebutuhan verifikasi atau klarifikasi; konflik tidak langsung membuktikan aduan salah.

## Policy dan Keamanan

Policy adalah hard constraint. Model confidence, trust, maupun utility tidak dapat melewatinya. Target P0 memakai OPA/Rego bundle terversi dengan hasil `ALLOW` atau `DENY`, rule ID, reason code, constraints, bundle version, dan timestamp.

| Policy | Tujuan |
|---|---|
| `POL-01` | Egress model/provider/data class berada pada allowlist. |
| `POL-02` | Authority valid untuk kategori, lokasi, dan masa berlaku. |
| `POL-03` | Semua field wajib memiliki dukungan evidence. |
| `POL-04` | Klarifikasi hanya ke chat pemilik kasus dan meminta data minimum. |
| `POL-05` | Kasus sensitif wajib menggunakan restricted visibility. |
| `POL-06` | Command memiliki decision ID, revisi terkini, scope, expiry, dan stable idempotency key. |
| `POL-07` | Attachment valid, private, dan memiliki retention class. |
| `POL-08` | Kill switch, tenant, budget, dan channel rule berlaku. |

Policy dievaluasi saat keputusan dibuat dan diperiksa ulang oleh Tool Gateway segera sebelum side effect untuk mencegah *time-of-check to time-of-use*.

### Privasi dan Gambar

P0 berjalan tanpa model visi lokal maupun redaksi gambar berbasis model lokal. Karena itu KAWAL tidak mengirim gambar ke VLM remote untuk menentukan apakah gambar itu aman.

Sebelum egress remote, gate deterministik non-visi memeriksa metadata biner/MIME, ukuran, role attachment, kategori aduan, serta flag sensitivitas dari teks/entitas. Bila gambar sensitif atau ambigu:

1. gambar tetap berada pada bucket Supabase Storage privat;
2. tidak ada VLM call atau signed URL yang dibuat;
3. gambar tidak dikirim ke broker sebagai binary/base64;
4. bila bukti visual bersifat decision-critical, KAWAL meminta deskripsi faktual melalui klarifikasi teks;
5. bila bukti hanya supplementary, text path dapat diteruskan tanpa menunggu VLM.

Jika policy mengizinkan egress, signed URL dibuat just-in-time dengan TTL awal maksimal 120 detik dan tidak disimpan pada log, event, atau database sebagai URL permanen.

### Aturan Data dan Telemetri

- Semua teks, attachment, output model, webhook, dan respons pihak ketiga adalah input tidak tepercaya.
- PII mentah, nomor telepon, token, authorization header, dan signed URL dilarang muncul pada log, error response, telemetry, atau label metrik.
- Media disimpan privat; broker hanya membawa reference, hash, MIME, dan metadata yang diizinkan.
- Akses agent dibatasi; agent tidak memiliki arbitrary shell, database, network, atau secret access.
- Sistem menerapkan deny-by-default, least privilege, schema validation, batas ukuran input, dan query terparameterisasi.

## Tiket, Idempotensi, dan Rekonsiliasi

Pembuatan tiket menggunakan idempotency key kanonik:

```text
{tenant_id}:{case_id}:ticket:create:v1
```

Untuk Ticket Simulator:

- key sama + payload hash sama mengembalikan receipt tiket yang sama;
- key sama + payload hash berbeda menghasilkan `409 Conflict`;
- bila timeout terjadi setelah commit, Tool Gateway harus memeriksa `GET /v1/operations/{idempotency_key}` sebelum membuat retry;
- receipt ticket menjadi dasar perubahan case menuju `TICKETED` dan pengiriman tracking ke pelapor.

Dengan demikian, sistem dapat memiliki delivery at-least-once di boundary jaringan, tetapi tetap menjaga satu pembuatan tiket untuk satu operasi idempoten.

## Target Evaluasi Riset

KAWAL akan dievaluasi terhadap baseline berikut:

- **B0:** rules-only;
- **B1:** single structured LLM;
- **B2:** static multi-model DAG;
- **B3:** confidence-only orchestrator;
- **B4:** always-LLM.

Ablasi mengukur dampak contextual trust, diagnosis konflik, adaptive escalation, deterministic policy, dan selective invocation. Evaluasi memakai manifest yang dibekukan, dataset sintetis dengan pemisahan family anti-kebocoran, human-written held-out set, serta paired cluster bootstrap 10.000 resample untuk confidence interval 95%.

Metrik meliputi kualitas aksi, safety/prohibited-action rate, coverage, latency, biaya, bandwidth, duplicate handling, dan reproduksibilitas audit.

## Status Implementasi Saat Ini

KAWAL berada pada tahap prototipe riset. Fokus evaluasi saat ini adalah harness X dengan penemuan sumber melalui Agent-Reach, konteks thread, dan fixture replay. Komponen decision layer, simulator, reliability, dan policy tetap tersedia untuk penelitian M1-M5.

| Komponen | Status saat ini |
|---|---|
| Penemuan sumber | Tersedia: adapter Agent-Reach untuk kolektor multi-kanal (`services/intake/social_reach.py`), pencarian X, dan pembacaan satu thread (`services/harness/sources.py`). Agent-Reach bersifat read-only. |
| Thread context | Tersedia: model `SourceThread` di `contracts/harness.py` dengan post utama, balasan, kutipan, hashtag, dan media; adapter live `AgentReachXThreadSource` serta replay `ReplayXThreadSource`. |
| Harness X | Tersedia: agen aturan dan agen LLM dengan guard source-intent, lokasi, PII, prompt injection, budget, trace, cassette, cache semantik, dan monitor console. |
| Kontrak data | Tersedia: model Pydantic untuk snapshot, analysis, policy, command, receipt, metadata attachment, dan skema M3 (BIO span, chunk coordinate, artifact manifest, benchmark metric). |
| Dataset & audit kebocoran | Generator trajektori sintetis multi-persona, partisi family terstratifikasi, dan mesin audit zero-leakage selesai. Pengumpulan held-out human-written masih menjadi blocker. |
| Chunking & agregasi teks | Engine sliding window 448/64 token dengan proyeksi dua arah global-lokal offset dan pelestarian source message ID teruji penuh. |
| Intelligence & kalibrasi lokal | Parser urutan BIO & span merger, TemperatureCalibrator & ECE metric, serta perangkuman densitas leksikal & BM25 reranker selesai. Bobot IndoBERT DAPT, four-head classifier, dan token classification NER head masih pending pelatihan eksternal. |
| Runtime & registry model | Registry metadata artifak, verifikasi SHA-256 streaming, enforcement zero-network, unavailable-safe fallback downstream, dan harness CPU benchmark selesai. Benchmark CPU FP32 riil menunggu tersedianya checkpoint bobot. |
| Policy | Stub Python fail-closed untuk `POL-02`, `POL-03`, dan `POL-06` dengan tiga yurisdiksi fiktif. Klien OPA fail-closed tersedia untuk pengujian. |
| Decision layer | Lima mode di `services/core/decision.py` tersedia dengan trust estimator, diagnosis konflik, VOI, egress gate, dan jalur `ESCALATE_TO_HUMAN` ke review lokal. |
| State dan outbox | Supabase PostgreSQL menyimpan inbox, state, snapshot, decision, command, audit trace, outbox atomik, dan tabel model artifact; relay ber-lease memulihkan event setelah crash. |
| Ticket Simulator | FastAPI in-memory: create, lookup operation, idempotent replay, conflict 409, dan operasi thread-safe. |
| Monitor console | FastAPI + SQLite lokal untuk scan X replay/live, inspeksi trust decision, dan draft forwarding. |

Berkas utama implementasi saat ini:

- [`contracts/models.py`](../contracts/models.py): kontrak domain Pydantic;
- [`services/harness/`](../services/harness/): agen, orchestrator, sumber Agent-Reach, pembaca thread, cache, dan sink;
- [`services/intake/social_reach.py`](../services/intake/social_reach.py): klien kolektor Agent-Reach;
- [`services/monitor/`](../services/monitor/): monitor console;
- [`services/core/decision.py`](../services/core/decision.py): trust, konflik, VOI, dan decision plan;
- [`services/simulator/app.py`](../services/simulator/app.py): API FastAPI simulator;
- [`docs/sources.md`](sources.md): panduan instalasi dan penggunaan Agent-Reach.

Prototype belum memvalidasi sesi Agent-Reach live di CI, Supabase Local live, Redpanda live, OPA/Rego live, bobot IndoBERT DAPT/four-head/NER terlatih, held-out human-written dataset, benchmark CPU FP32 riil dengan model penuh, ModelGateway live, VLM/LLM remote, trust calculation dengan data lapangan, conflict engine pada data berlabel, klarifikasi interaktif live, fault injection lengkap, maupun evaluasi tesis. Status terperinci dicatat pada [milestone.md](milestone.md).

## Roadmap

| Milestone | Fokus |
|---|---|
| M0 | Spesifikasi, desain, dan keputusan arsitektur. |
| M1 | Fondasi data dan vertical slice replay-to-ticket. |
| M2 | Thread context, Agent-Reach source discovery, dan replay fixture. |
| M3 | Dataset sintetis, IndoBERT, NER, retrieval, dan kalibrasi. |
| M4 | Orchestrator lengkap, trust, conflict, VOI, serta OPA policy. |
| M5 | Klarifikasi, simulator lengkap, reliability, DLQ, dan fault injection. |
| M6 | Baseline, ablasi, evaluasi statistik, dan reproducibility guide. |

Rencana detail terdapat pada [plan.md](plan.md), sementara pekerjaan yang benar-benar telah selesai atau masih berjalan dicatat pada [milestone.md](milestone.md). PRD lengkap berada pada [PRD.md](PRD.md), desain antarmuka pada [DESIGN.md](DESIGN.md), dan ketentuan keamanan pada [SECURITY.md](SECURITY.md).
