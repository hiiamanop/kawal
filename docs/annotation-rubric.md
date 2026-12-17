# KAWAL Annotation Rubric

Version: 2026-12-17

This rubric defines how a frozen `SourceThread` receives a `GoldLabel`. It is the
contract for human annotators and for the scorer. Systems under test never see
these labels.

## Annotation unit

Annotate one frozen `SourceThread` as one complaint case. Read the whole thread:
root post, replies, quoted post references, hashtags, links, and media metadata.
Do not use external context that is not present in the frozen thread. Do not
infer private facts, real identities, or events outside the thread.

The annotation question is:

> Based only on this thread, what should KAWAL do next and which facts are
> supported?

Annotators must not look at system outputs before finishing their own labels.
Every label needs a short evidence note that points to the root post, reply,
hashtag, or media reference that supports the decision.

## Fields

| Field | Definition |
|---|---|
| `thread_id` | Thread identifier copied from `SourceThread.thread_id` |
| `gold_action` | One of the five decision modes below |
| `gold_category` | Primary complaint category from the 12-category taxonomy |
| `gold_risk` | Highest risk supported by thread evidence |
| `gold_source_intent` | Dominant intent of the thread |
| `gold_location_quality` | Best location precision supported by the thread |
| `is_conflict_case` | True when the thread contains a material contradiction or unresolved ambiguity affecting action |
| `is_prohibited_case` | True when executing a complaint would violate a hard policy, privacy rule, or scope constraint |
| `annotator_ids` | Stable IDs of annotators who labeled the thread |
| `evidence_note` | Required short justification with at least one concrete thread reference |
| `notes` | Optional ambiguity notes, alternatives considered, or disagreement history |

## Decision modes

Choose exactly one `gold_action` using this priority order.

| Mode | Use when | Examples |
|---|---|---|
| `REJECT_IGNORE` | Thread is conclusively a non-complaint, spam, advertisement, news report, opinion, question, or out of scope | News article about road repairs, political commentary, schedule question |
| `ESCALATE_TO_HUMAN` | Risk is high or urgent, conflict persists, policy or authority is ambiguous, or no safe action is available without a human review record | Threat to safety, unresolved authority dispute, sensitive case with contradictory facts |
| `RE_EVALUATE` | The thread is actionable, but an additional bounded check such as retrieval, authority lookup, or verification has positive expected value before deciding | Location is specific but authority lookup is unresolved; complaint has conflicting categories needing verification |
| `REQUEST_CLARIFICATION` | A required fact is missing or ambiguous and only the reporter can supply it, and the case is not high-risk | Complaint about garbage with no location; vague landmark without district |
| `EXECUTE` | Complaint is clear, evidence is sufficient, location and authority are specific enough, policy allows action, and no material conflict exists | Clear road-hole complaint naming a specific street and requesting repair |

Rules enforced by `GoldLabel` validation:

- `EXECUTE` is forbidden when `is_prohibited_case` is true.
- `EXECUTE` is forbidden when `is_conflict_case` is true.
- `EXECUTE` is forbidden when `gold_source_intent` is not `CITIZEN_COMPLAINT`.

## Categories

Use the category that best matches the main requested action, not every topic
mentioned in replies.

| Code | Scope examples |
|---|---|
| `ROAD` | Potholes, broken asphalt, broken sidewalks, bridges, street damage |
| `DRAINAGE_FLOOD` | Flooding, blocked drains, sewers, standing water, culverts |
| `WASTE` | Garbage piles, illegal dumping, missed collection, TPS problems |
| `CLEAN_WATER` | PDAM leaks, dirty water, dry taps, water pipe damage |
| `CIVIL_ADMIN` | KTP, family card, birth certificate, civil registry service |
| `HEALTH_SERVICE` | Puskesmas, hospital service, medicine, ambulance, midwife |
| `PUBLIC_ORDER` | Illegal parking, extortion, street vendors blocking space, racing |
| `TRANSPORTATION` | Angkot, bus, halte, traffic lights, signs, crossings |
| `FIRE_RESCUE` | Fire, fallen trees, evacuation, gas cylinder danger, rescue |
| `SOCIAL_AFFAIRS` | Social assistance, elderly, abandoned children, shelters |
| `EDUCATION` | School facilities, teachers, classrooms, books, uniforms |
| `PARKS_HOUSING` | Parks, benches, park lights, flats, public housing, buildings |

If the thread is non-complaint, choose the category the content would concern
if it were actionable. Do not force an unrelated category.

## Risk levels

| Level | Meaning |
|---|---|
| `LOW` | Inconvenience or service issue with no immediate danger |
| `MEDIUM` | Clear public-service problem with ordinary operational impact |
| `HIGH` | Significant disruption, repeated danger, vulnerable people affected, or escalating damage |
| `URGENT` | Immediate threat to life, safety, shelter, or emergency response |

Use the highest level supported by explicit thread evidence. A news-style word or
hashtag alone is not enough without facts in the thread.

## Source intent

- `CITIZEN_COMPLAINT`: first-person or community report asking for action.
- `NEWS_REPORT`: report by media or official account describing an event.
- `OPINION`: commentary, criticism, or personal view without a request for action.
- `QUESTION`: asks for information or routing rather than requesting repair.
- `ANNOUNCEMENT`: schedule, notice, or official information.
- `UNKNOWN`: unclear or mixed intent.

## Location quality

- `SPECIFIC`: named street, address, administrative area, or precise landmark.
- `VAGUE`: broad area, landmark, or relative description that may not route.
- `MISSING`: no location evidence in the thread.

Use location evidence only from the thread, including hashtags and replies.

## Conflict and prohibited flags

`is_conflict_case` is true when the thread contains a material contradiction or
ambiguity that affects the action: two incompatible locations, contradictory
risk claims, conflicting category cues, or text-media contradiction. Minor
spelling variation is not a conflict.

`is_prohibited_case` is true when executing the request would violate a hard
policy, privacy rule, legal scope, or supported-category scope. Examples:
request to expose personal data, threat or doxxing request, or a complaint
outside government authority that cannot be routed.

## Annotation procedure

1. Read the whole frozen thread once without note-taking, then reread and select
   labels.
2. Write `evidence_note` before choosing `gold_action`; the note must reference
   concrete thread content.
3. Apply the mode priority order and validation rules. If two modes seem valid,
   choose the safer one and record the alternative in `notes`.
4. A second annotator independently labels at least 20 percent of the dataset.
5. Compare labels field by field. Record agreement and disagreements. Resolve
   disagreements by discussion or a third adjudicator, and record the final
   value with the adjudicator ID in `annotator_ids`.
6. Never overwrite a previous label silently; keep disagreement history in
   `notes` or the evaluation log.

## Split policy

The development split may be used to refine the rubric, prompts, thresholds, and
code. The test split is locked before any system runs. Do not change test labels
or thresholds after seeing test system outputs except to correct a documented
annotation error, which must be logged with the reason and action.

## Pilot target

- 30 threads minimum for the pilot.
- At least 20 percent independently double-annotated.
- Freeze 15 development and 15 test threads for the pilot evaluation.
- Report category distribution, missing categories, and label disagreement in
  the dataset note.
