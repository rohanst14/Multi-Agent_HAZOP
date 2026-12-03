# Implementation notes

## Components
- Backend: local threaded HTTP server and asynchronous study jobs.
- Prompt library: injected helper functions prevent circular imports.
- P&ID parser: local OpenCV and Tesseract extraction, optional vision callback, merged structured output. The standalone parser is included separately; the supplied backend does not directly import it.

## HTTP interface
- GET /api/health
- GET /api/models
- POST /api/hazop
- GET /api/jobs/{id}
- GET /api/jobs/{id}/status
- POST /api/jobs/{id}/stop
- GET /api/jobs/{id}/report.docx
- GET /api/jobs/{id}/worksheet.xlsx

The original browser frontend (src/static/) is required to launch the backend as provided. Do not commit API keys, confidential P&IDs or generated study records. External model calls may transmit supplied study data to the configured provider.

## Case-study report and worksheet

The [HAZOP technical report](HAZOP_Technical_Report.docx) documents the detailed case study, including the consolidated worksheet and all 172 final atomic scenario records. The complete final atomic worksheet and supporting voting and scenario-change records are available separately as the [GPT-6.1-sol HAZOP worksheet (Excel)](GPT6.1_HAZOP_Worksheet_review.xlsx).

The Round 2 panel assessed 173 preliminary scenarios. During Round 3, the Chair rejected N-001-R1-036 and N-001-R1-038 as duplicate entries and added N-002-R2N-001. This yields 172 final atomic scenarios. Table 6 of the manuscript describes the preliminary Round 2 cohort; Table 1 describes the finalized Round 3 cohort.

## Validation
All three supplied modules passed Python AST parsing and both backend and parser imported successfully in the local environment after filename normalization. Git blob hashes match the uploaded source text. Live provider requests, frontend startup and a full HAZOP study were not exercised. The original report remains unchanged.
