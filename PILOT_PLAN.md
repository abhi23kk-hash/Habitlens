# HabitLens Real-User Pilot Framework

## Status

This is a preparation document only. No real-user participant counts, outcomes, calibration values or clinical conclusions are claimed.

## Gate before recruiting

The pilot is **not ready to recruit**. Before enabling enrollment, the study owner must complete and document all of the following:

- Obtain the applicable research, ethics and privacy reviews for the intended participants and setting.
- Finalize the protocol, eligibility and exclusion rules, recruitment process, target sample size, outcomes, analysis plan and stop thresholds.
- Provide approved, versioned consent text; never use placeholder text as a participant notice.
- Review hosting, access control, transport and storage protection, retention, incident response, export and deletion for the actual study environment. The local development server is not a participant-hosting deployment.
- Verify the end-to-end flows and PWA behavior on the browsers and devices the study will support.
- Test consent, withdrawal, export and deletion with isolated test accounts before any participant data is collected.

The repository does not supply approvals, a completed protocol, a production hosting environment or recruited participants. These items cannot be inferred from code tests or synthetic simulations.

The app exposes pilot framework operations:

- `GET /api/pilot/config` (enrollment is disabled until the owner configures the approved notice and version)
- `POST /api/pilot/consent`
- `DELETE /api/pilot/consent` (withdraws consent and stops future pilot-event logging; historical events remain subject to the approved retention policy)
- `GET /api/pilot/status`
- `POST /api/pilot/events`

These records support consent and operational pilot tracking. They do not create real-user evidence or calibration results.
The frontend records consent only after the configured notice is shown and the user affirmatively agrees. The user can withdraw through the Pilot status page; withdrawal stops future event logging but does not erase historical events. Account/data deletion is a separate operation and must follow the approved retention policy. Check-in, experiment, adherence, and export events are recorded by the backend only for consented accounts.

## Purpose

Assess whether users can complete daily check-ins, understand cautious evidence wording and complete long-running self-experiments without harm or overinterpretation.

## Entry criteria

- Participants are adults who provide informed consent.
- The study clearly identifies HabitLens as a wellness observation tool, not a diagnostic or treatment system.
- Participants can use a supported browser and device.
- Sensitive or high-risk participants are excluded according to the final ethics/safety protocol.

## Proposed feasibility protocol (requires review and approval)

The following is a protocol draft, not an approved study or recruitment invitation. A study owner must finalize it with the relevant ethics/privacy reviewers before enabling enrollment.

- **Objective:** assess usability, data completeness, comprehension of uncertainty, and safe use. This is a feasibility study, not a test of health benefit or statistical calibration.
- **Proposed sample:** up to 30 consenting adults recruited from the approved population. This is a pragmatic feasibility target, not a power calculation; do not make efficacy claims from this sample.
- **Duration:** 42 consecutive days of optional daily check-ins. Participants may stop at any time. A separate, optional randomized experiment may continue for its chosen duration (typically 42 days) only after separate explanation and consent; it is not required for pilot completion.
- **Check-in burden:** ask participants to record only available observations and context; target median completion time under two minutes. Measure actual duration using an explicitly disclosed, minimally precise timer, and allow pause/skip rather than inventing missing values.
- **Consent:** before enrollment or any study-event tracking, show a versioned notice covering purpose, study/non-clinical status, duration, fields/events collected, foreseeable privacy and interpretation risks, local browser storage, any server-side account/operational records, no external-AI processing of personal findings, export/deletion, voluntary participation, withdrawal without penalty, support and investigator/ethics contacts, and limits of confidentiality. Require affirmative agreement; record consent text version and timestamp. Declining must not create a pilot-consent or event record.
- **Privacy and security gate:** use only an approved hosted environment with TLS, least-privilege access, reviewed authentication/session handling, encrypted backups, retention/deletion controls, incident response, and separation of contact details from study data. HabitLens currently stores personal analysis in browser IndexedDB and uses a backend for authentication/legacy operations; this development setup is not cleared for sensitive participant data. Do not recruit until the deployment architecture and data-flow diagram are reviewed. Keep Gemini/external AI disabled for participant accounts.
- **Retention draft:** retain identifiable contact/account data only as long as needed for approved follow-up, and delete or de-identify it at the approved study close; set the actual period in the consent and protocol before enrollment. Participants must be able to export and request withdrawal/deletion subject to any approved record-retention obligations.

### Pre-specified feasibility outcomes and analysis

Report denominators, missingness, and 95% Wilson intervals for proportions; use medians and interquartile ranges for time and completion counts. Do not replace missing check-ins with zero or exclude withdrawn participants from the flow diagram.

Proposed operational thresholds (to be approved before recruitment): at least 70% of enrolled participants complete 21 or more check-ins; at least 60% remain active on day 42; median check-in time is under two minutes; at least 80% correctly identify that an observational association is not causal; and no unresolved serious privacy or safety incident occurs. These are decision thresholds for usability follow-up, not achieved results or clinical standards. Summarize check-in completion as observed days / eligible participant-days, report reasons for missingness when volunteered, and show participant-level distributions without exposing identities.

Personal Ridge estimates and five-day bootstrap intervals are exploratory. Do not pool personal coefficients as a population treatment effect. Report interval calibration only from pre-specified synthetic known-truth simulations or an independent dataset with a defensible truth target; real-world observational diaries alone do not reveal causal truth. For completed randomized experiments, report assigned-condition intention-to-treat differences and randomization intervals, adherence, missing outcomes, time-trend adjustment, and carryover limitations; keep each participant's evidence separate and do not claim efficacy. Any additional outcomes or subgroup analyses must be labelled exploratory and account for multiplicity.

## Pilot phases

1. Onboarding and informed consent.
2. Data-minimization confirmation and account setup.
3. 30-second daily check-ins.
4. Initial 21-day observation period.
5. Optional longer personal experiment.
6. Exit survey, export/deletion verification and feedback.

## Required measurements

- Day-21 retention.
- Check-in completion and missingness.
- Adherence to experiment assignments.
- Experiment completion rate.
- Time to complete a check-in.
- Comprehension of uncertainty wording.
- Overtrust or confusion events.
- Export and deletion success.
- Safety incidents and support requests.
- Device/browser PWA installation and offline behavior.

## Guardrails

- Synthetic data remains visibly labelled and never enters personal records.
- Missing outcomes are not treated as zero.
- No result is called proven.
- Small effects and low-adherence periods remain inconclusive.
- Persistent distress or sleep problems receive professional-care guidance.
- No participant-level observations are published without de-identification and consent.

## Analysis plan

- Report predefined retention and adherence targets before recruitment.
- Separate onboarding dropout, day-21 completion and experiment completion.
- Assess missingness, metric grade distribution and interval stability.
- Compare predicted effect calibrations only after sufficient real observations exist.
- Do not fabricate real-user calibration, false-link or power estimates.

## Stop criteria

- A serious privacy or safety event occurs.
- Data loss exceeds the predefined acceptable threshold.
- The product presents causal or diagnostic claims.
- The core data collection or deletion flow cannot be verified.
