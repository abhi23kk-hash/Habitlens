# HabitLens Real-User Pilot Framework

## Status

This is a preparation document only. No real-user participant counts, outcomes, calibration values or clinical conclusions are claimed.

The app exposes pilot framework operations:

- `GET /api/pilot/config` (enrollment is disabled until the owner configures the approved notice and version)
- `POST /api/pilot/consent`
- `GET /api/pilot/status`
- `POST /api/pilot/events`

These records support consent and operational pilot tracking. They do not create real-user evidence or calibration results.
The frontend records consent only after the configured notice is shown and the user affirmatively agrees. Check-in, experiment, adherence, and export events are recorded by the backend only for consented accounts.

## Purpose

Assess whether users can complete daily check-ins, understand cautious evidence wording and complete long-running self-experiments without harm or overinterpretation.

## Entry criteria

- Participants are adults who provide informed consent.
- The study clearly identifies HabitLens as a wellness observation tool, not a diagnostic or treatment system.
- Participants can use a supported browser and device.
- Sensitive or high-risk participants are excluded according to the final ethics/safety protocol.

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
