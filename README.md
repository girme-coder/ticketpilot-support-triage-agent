# TicketPilot: Support Ticket Triage Agent

A Python-based AI agent project powered by Google's Gemini API, demonstrating manual function calling and integration between an LLM and external Python functions.

## Overview

TicketPilot reads each support ticket in `tickets.json`, lets Gemini choose which tools to call, and prints a category, the tools used and a drafted reply.

## How It Works

1. The ticket and system prompt are sent to the model (`gemini-3.5-flash-lite`).
2. Requested tools run in Python: order lookup, customer lookup, category classification, refund eligibility, human escalation, and policy search.
3. Results go back to the model until it answers without a tool call, with at most 6 tool rounds.
4. The tools use mock in-memory data. The escalation tool records a reason and contributes to a usage count; it does not contact a real human or support system.

## Policy Knowledge Base

Sample rules live in `policies/*.txt`. `policy_retrieval.py` packs paragraphs into chunks and embeds them with `gemini-embedding-2`. Vectors are cached in `policy_cache.json`, keyed by a hash of the model and chunk, so only new or edited chunks are embedded again.

Retrieval is a tool, `search_policy_docs`, that the model calls inside the same loop as the other tools. The prompt requires it before any refund, deadline or policy claim. Replies list the chunk IDs used (`refund_policy.txt#1`), and IDs that were never retrieved are flagged. This check does not prove that a chunk supports the claim.

## Requirements

- Python 3.10+
- Google Gemini API key

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

The application loads the API key through `python-dotenv`.

## Run

```bash
python main.py
```

Runs all sample tickets and makes Gemini API requests. You can process one ticket
or compare the original category rule with the prompt correction:

```bash
python main.py T07
python main.py T09 --baseline
python main.py T09
python main.py T12 --max-tool-rounds 1
```

`--max-tool-rounds` limits model-requested tool rounds per ticket. The offline
tests use fake model responses to verify both multiple tool rounds and the cap
without calling Gemini:

```bash
python test_agent.py
```

The `--baseline` example intentionally restores the earlier instruction to trust
the keyword classifier. T09 includes "error" in a shipping question, so the
keyword guess is `bug`; the normal prompt tells the model to prioritize the
customer's actual request. The batch summary also reports how many tickets used
the escalation tool. Running either agent command makes API requests.

## Dependencies

- `google-genai==3.11.1`
- `python-dotenv==1.2.4`

## Project Structure

```text
ticketpilot-support-triage-agent/
├── main.py
├── policy_retrieval.py
├── policies/
├── test_agent.py
├── tickets.json
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

**Note:** `.env` contains secrets and should never be committed to version control.

## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=3244)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=3244