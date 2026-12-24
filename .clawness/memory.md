# Project lessons (Clawness memory)
<!-- Clawness retrieves from this file each prompt: `## Always` entries are
     injected every turn (keep to 3), `## Lessons` entries only when they match
     the prompt. Tell Claude "remember this: ..." or append a bullet yourself
     (one line, <=120 chars, newest at the bottom). Only lessons that would cost
     real rework if forgotten belong here — not a session log. See ENF-MEM-001. -->

## Always

## Lessons
- api_schemas.py RunResultResponse is extra=forbid: new orchestrator summary keys need a field or /results 500s
- React UI (FIRELINE_UI=react) is outdated; place/fire features exist only in static frontend/app.js
- places.py: Open-Meteo elevation bills per point (hourly quota); use terrain tiles. Never put keys in .env.example
