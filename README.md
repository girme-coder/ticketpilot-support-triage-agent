# TicketPilot: Support Ticket Triage Agent

A Python-based AI agent project powered by Google's Gemini API, demonstrating manual function calling and integration between an LLM and external Python functions.

## Overview

TicketPilot explores how Gemini can use external tools to retrieve information and support automated task execution.

The current implementation demonstrates the function-calling mechanism through an order-status lookup tool backed by a mock order database. This serves as a foundation for building the support ticket triage agent.

## How It Works

1. **Define the tool:** Implement `lookup_order_status()` in Python.
2. **Register the tool:** Store the function in `TOOLS_REGISTRY`.
3. **Declare the schema:** Define the tool's name, description, and JSON parameters.
4. **Configure Gemini:** Pass the tool declaration to `GenerateContentConfig` and disable automatic function calling.
5. **Request a tool call:** Gemini decides whether the tool is needed.
6. **Execute the function:** Extract the model-generated arguments and invoke the registered Python function.
7. **Return the result:** Append the model's function-call content and the function response to the conversation.
8. **Generate the answer:** Send the updated conversation back to Gemini.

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

The script demonstrates both a successful order lookup and an unknown order ID.

## Dependencies

- `google-genai==3.11.1`
- `python-dotenv==1.2.4`

## Project Structure

```text
ticketpilot-support-triage-agent/
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

**Note:** `.env` contains secrets and should never be committed to version control.