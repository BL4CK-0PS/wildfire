# Mandatory Adaption AI Integration

Organizer requirement: Adaption AI must be meaningfully integrated and usage considered in judging. A dashboard chatbot or decorative AI text is not sufficient.

Registration/credit activation link:
https://adaptionlabs.ai/app/auth/referral?ref=
Each team member should register individually as directed. Verify credits in the account.

## FIRELINE roles
### Tactical Intelligence
Adaption receives compact tactical context and proposes strategy (asset protection, head fire, flank containment, resource conservation), objective weights, prioritized sectors/assets, planning horizon and rationale. Local optimizer converts directive to assignments; validator checks before execution.

### Mission adaptation
Adaption interprets new mission instructions into a proposed MissionConfig delta. Scenario compiler validates it. No arbitrary code execution or direct engine mutation.

## Reliability/security
- Fixed schema and enums; numeric bounds and coordinate validation.
- Reject invalid/stale directives.
- Timeout/API failure/malformed response → deterministic fallback.
- Log context summary, response, validation, plan and outcomes; protect secrets.
- Do not call hosted AI every physics substep.
- Keep API keys in environment variables; never commit or expose them to frontend.
- Hosted inference requires connectivity; do not claim it is fully offline.
- Core simulation should run offline with a verified local model or deterministic fallback.

## Evidence
Compare free burn, deterministic policy and Adaption-guided policy on matched scenario/seed sets. Show directive acceptance/rejection, directive-to-plan trace, changed strategy/config, outcomes, latency and fallback rate.

## Custom model
Dataset adaptation or model training/export can be attempted if supported/time/credits allow. Do not make fine-tuning the sole integration path. First prove working Adaption workflow and measurable tactical influence; then verify local checkpoint loading.
