# Changelog

Feature-level summary of each release. Experimental data, recordings and results are never part of this repository.

## v0.0.3
- Repository cleanup: neutral examples, changelog moved out of the README / docs

## v0.0.2
- Automatic split of a recording into runs; start / goal line clipped to the visible ladder section
- Run selector in the gate editor, per-run table in the CSV export
- More robust OpenCV tracking (scale fix, continuity-first blob choice, heading toward the goal)
- Slip evidence only below the rung line under the body; candidates outside runs dropped
- Sessions restored after a server restart; deinterlaced constant-frame-rate preview

## v0.0.1
- First release: digital-twin replay, slip validation UI, MP4 / CSV / JSON export, desktop builds
