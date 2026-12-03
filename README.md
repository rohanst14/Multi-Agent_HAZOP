# HAZOP Automation through Multi-Agent Collaboration

**LLM-assisted hazard and operability studies for process systems**

A research implementation of a structured multi-agent HAZOP workshop. The backend coordinates a panel chair, P&ID image parser, five engineering specialists and a scribe/report agent, retaining scenario lineage, review decisions and evidence.

## Multi-Agent HAZOP Framework

![Multi-Agent HAZOP Framework](docs/hazop-framework-white.png)

*Framework overview of HAZOP automation through multi-agent collaboration.*

The review protocol separates scenario credibility from safeguard and action quality. Agreement is tracked separately from technical validity; incomplete review coverage and dissent are retained. The standalone P&ID parser provides local CV/OCR and vision-model fusion.

## Case-study report and HAZOP worksheet

The GPT-6.1-sol procedural HAZOP case study is documented in two files:

| File | Contents |
|---|---|
| **[HAZOP technical report (Word)](docs/HAZOP_Technical_Report.docx)** | Process and procedure basis, final consolidated HAZOP findings, action register, atomic scenario schedule, panel review trace and Chair adjudications |
| **[GPT-6.1-sol HAZOP worksheet (Excel)](docs/GPT6.1_HAZOP_Worksheet_review.xlsx)** | Complete 172-scenario final worksheet, validity assessments, panel voting records, and separate records of the two Chair-rejected scenarios and the one Chair-introduced scenario |

The distinction between the reported populations is important: **Round 2 reviewed 173 preliminary scenarios** (Table 6 of the manuscript), while **Round 3 retained 171, rejected two duplicate scenarios and introduced one**, producing **172 final scenarios** (Table 1). Panel agreement and technical validity are separate assessments.

GitHub may not display a full preview of the Excel or Word attachments. Open the linked files in Microsoft Excel/Word or download them using GitHub's **Download raw file** control.

## Source code

| Module | Responsibility |
|---|---|
| [hazop_backend.py](src/hazop_backend.py) | Job orchestration, provider adapters, expert rounds, chair decisions, HTTP API and document export |
| [hazop_prompts.py](src/hazop_prompts.py) | Role-specific prompts, JSON schemas and evidence-grounding rules |
| [pid_parser.py](src/pid_parser.py) | OpenCV image processing, Tesseract OCR, tag extraction and optional vision fusion |

## Setup and verification

Python 3.10+ recommended. From the repository root:

```bash
python -m venv .venv
# Activate the environment for your OS.
python -m pip install -r requirements.txt
python -m compileall -q src
python src/pid_parser.py path/to/drawing.png
```

Install the Tesseract executable separately for OCR. The backend uses Python standard-library HTTP clients for OpenAI, Anthropic, Gemini and Ollama. Model availability and credentials depend on the configured provider. 

The backend expects its browser assets in `src/static/`; those assets were not supplied with this source release. Once the original frontend is present, start with `python src/hazop_backend.py` (default localhost port 8010). The separate CV parser can be exercised independently.

See [technical notes](docs/implementation.md) for endpoints and validation scope. AI-generated HAZOP findings require qualified engineering review before operational use.

