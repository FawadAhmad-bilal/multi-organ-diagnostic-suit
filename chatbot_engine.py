import json
import os

import streamlit as st
from ddgs import DDGS
from groq import Groq

MODEL = "openai/gpt-oss-120b"
MAX_TOOL_ROUNDS = 3
MAX_HISTORY = 10

SYSTEM_PROMPT = """You are a helpful assistant. Reply in the same language as the user.
The ONLY tool you have is web_search. Never call any other tool (no web_open, no browser).
Use web_search for current events, news, weather, prices, or anything you are not sure about.
Do at most 2 searches, then answer from the snippets you got.

Always format your answer in Markdown like this:

### Answer
A short direct answer in 1-3 sentences.

### Details
- Key point 1
- Key point 2
- Key point 3

### Sources
- [Title](url)
(Include Sources only if you used web_search, otherwise skip this section.)
"""

FINAL_NUDGE = (
    "Using the information above, write the final answer now in the required format. "
    "Do not call any tools."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"],
            },
        },
    }
]


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


def web_search(query, max_results=5):
    try:
        results = DDGS().text(query, max_results=max_results)
    except Exception as exc:
        return [{"error": str(exc)}]
    output = []
    for r in results:
        output.append({
            "title": r.get("title"),
            "url": r.get("href"),
            "snippet": r.get("body"),
        })
    return output


def final_answer(client, messages):
    """Last call: no tools. If the model still tries a tool, return a friendly message."""
    messages = messages + [{"role": "user", "content": FINAL_NUDGE}]
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.4,
            max_tokens=2048,
        )
        return resp.choices[0].message.content
    except Exception:
        return "Search results mil gaye lekin model final answer nahi bana paya. Dobara try karo."


def ask(history, use_search=True, status=None):
    """history = [{"role": "user" or "assistant", "content": "..."}]. Returns answer text."""
    client = Groq(api_key=get_api_key())
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history[-MAX_HISTORY:]

    if not use_search:
        return final_answer(client, messages)

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.4,
                max_tokens=2048,
            )
        except Exception:
            break
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content

        tool_calls = []
        for tc in msg.tool_calls:
            tool_calls.append({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            })
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": tool_calls,
        })

        for tc in msg.tool_calls:
            if tc.function.name != "web_search":
                results = [{"error": "Unknown tool. Use web_search only."}]
            else:
                args = json.loads(tc.function.arguments or "{}")
                query = args.get("query", "")
                if status is not None:
                    status.write(f"🔎 Searching: {query}")
                results = web_search(query)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(results),
            })

    return final_answer(client, messages)
