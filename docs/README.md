# docs/

Reference documents for future agents working on this project.

## Files

- **[label-studio-frontend.md](./label-studio-frontend.md)** — Label Studio UI/frontend findings: interactive annotation trigger quirks, XML label config constraints, what can/cannot be controlled from the ML backend side, and the exact structure of `context` sent to `predict()`.

- **[label-studio-backend.md](./label-studio-backend.md)** — ML backend API findings: how `predict()` is called, reading label config and extra_params, video file download, the exact `videorectangle` result format, multi-object pass-through pattern, and `ModelResponse` usage.

- **[sam2-integration.md](./sam2-integration.md)** — SAM2 integration findings: setup, key API calls, frame extraction convention, BFloat16/Float32 dtype mismatch root cause and fix, point prompt scaling, per-object independent propagation windows, mask→bbox conversion, and inference state caching.

## Primary source file

All logic lives in `../model.py`. The docs above capture findings and non-obvious decisions made during development so future agents can understand *why* the code is structured the way it is without re-discovering the same bugs.
