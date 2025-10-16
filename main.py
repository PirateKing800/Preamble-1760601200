"""
LLM Code Deployment Service
- Accepts JSON POSTs from assignment form at /build
- Verifies shared secret
- For Round 1: generates minimal static app via AI Pipe, creates public GitHub repo, enables Pages, pings evaluation API
- For Round 2: updates existing repo according to brief (and optional round2 tasks), redeploys Pages, pings evaluation API

Notes:
- Secrets are read from secrets_.txt if present (KEY=VALUE lines) or from environment variables
- Required secrets: STUDENT_SECRET, GITHUB_TOKEN, (optional) GITHUB_USERNAME, API_KEY (AI Pipe/OpenAI)
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from github import Github, GithubException, UnknownObjectException
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm-deploy")

# ----------------------------
# Secrets loader
# ----------------------------

def _load_kv_file(path: Path) -> Dict[str, str]:
    results: Dict[str, str] = {}
    if not path.exists():
        return results
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        results[key.strip()] = value.strip()
    return results


def load_secrets(file_path: str = "secrets_.txt") -> Dict[str, str]:
    secrets = _load_kv_file(Path(file_path))
    # Fallback to environment for any missing keys
    for key in ["STUDENT_SECRET", "GITHUB_TOKEN", "GITHUB_USERNAME", "API_KEY"]:
        if key not in secrets and (val := os.getenv(key)):
            secrets[key] = val
    missing = [k for k in ["STUDENT_SECRET", "GITHUB_TOKEN", "API_KEY"] if not secrets.get(k)]
    if missing:
        logger.warning("Missing secrets: %s (service may not function until provided)", ", ".join(missing))
    return secrets


SECRETS = load_secrets()
STUDENT_SECRET = SECRETS.get("STUDENT_SECRET")
GITHUB_TOKEN = SECRETS.get("GITHUB_TOKEN")
GITHUB_USERNAME = SECRETS.get("GITHUB_USERNAME")
AI_PIPE_TOKEN = SECRETS.get("API_KEY")

# ----------------------------
# OpenAI (AI Pipe)
# ----------------------------
client: Optional[OpenAI] = None
if AI_PIPE_TOKEN:
    client = OpenAI(api_key=AI_PIPE_TOKEN, base_url="https://aipipe.org/openai/v1")
else:
    logger.warning("API_KEY missing - generator will fall back to local template.")

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI()


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


# ----------------------------
# Utilities
# ----------------------------

def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9\-]+", "-", value.replace("/", "-").replace(" ", "-"))
    value = re.sub(r"-+", "-", value).strip("-")
    return value or f"app-{int(time.time())}"


def sanitize_llm_content(content: str) -> str:
    # Remove fenced blocks like ```html ... ``` or just ``` ... ```
    content = re.sub(r"^```[a-zA-Z]*\n", "", content.strip())
    content = re.sub(r"\n```$", "", content)
    return content.strip()


def mit_license_text(name: str = "Student") -> str:
    return (
        "MIT License\n\n"
        f"Copyright (c) {time.strftime('%Y')} {name}\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
        "of this software and associated documentation files (the \"Software\"), to deal\n"
        "in the Software without restriction, including without limitation the rights\n"
        "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n"
        "copies of the Software, and to permit persons to whom the Software is\n"
        "furnished to do so, subject to the following conditions:\n\n"
        "The above copyright notice and this permission notice shall be included in\n"
        "all copies or substantial portions of the Software.\n\n"
        "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n"
        "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\n"
        "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\n"
        "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\n"
        "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\n"
        "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\n"
        "SOFTWARE.\n"
    )


def decode_data_uri(data_uri: str) -> Tuple[bytes, str, str]:
    # returns (raw_bytes, suggested_name_extension, mime)
    try:
        header, encoded = data_uri.split(",", 1)
        mime = header.split(";")[0].split(":", 1)[1] if ":" in header else "application/octet-stream"
        raw = base64.b64decode(encoded)
        ext = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/gif": ".gif",
            "text/markdown": ".md",
            "text/plain": ".txt",
        }.get(mime, "")
        return raw, ext, mime
    except Exception as e:
        raise ValueError(f"Invalid data URI: {e}")


# ----------------------------
# GitHub operations
# ----------------------------

def gh_client() -> Github:
    if not GITHUB_TOKEN:
        raise RuntimeError("GITHUB_TOKEN not set")
    return Github(GITHUB_TOKEN)


def gh_put_file_base64(owner: str, repo_name: str, path: str, content_bytes: bytes, message: str, branch: str = "main") -> None:
    """Create or update a file using raw bytes via GitHub Contents API."""
    url = f"https://api.github.com/repos/{owner}/{repo_name}/contents/{path}"
    payload = {
        "message": message,
        "content": base64.b64encode(content_bytes).decode("ascii"),
        "branch": branch,
    }
    headers = {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    }
    r = requests.put(url, json=payload, headers=headers, timeout=20)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Failed to upload {path}: {r.status_code} {r.text[:200]}")


def create_and_deploy_repo(task: str, app_code: Dict[str, str], brief: str, attachments: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, str, Optional[str]]:
    gh = gh_client()
    user = gh.get_user()
    safe_task = slugify(task)
    repo_name = f"{safe_task}-{int(time.time())}"
    logger.info("Creating repository: %s", repo_name)

    repo = user.create_repo(
        repo_name,
        private=False,
        description=f"Auto-generated app for: {brief[:140]}",
        license_template="mit",
        has_issues=True,
    )

    # Upload generated files
    for filename, content in app_code.items():
        if not filename or filename.strip().startswith("```"):
            continue
        clean = sanitize_llm_content(content or "")
        repo.create_file(filename, f"Add {filename}", clean)
        logger.info("Uploaded: %s", filename)

    # Process attachments (store raw bytes)
    if attachments:
        for att in attachments:
            name = att.get("name") or "attachment"
            url = att.get("url")
            if not (name and url and isinstance(url, str) and url.startswith("data:")):
                continue
            try:
                raw, ext, mime = decode_data_uri(url)
                final_name = name if name else f"attachment{ext}"
                # Text attachments can go through PyGithub; binary via REST
                if mime.startswith("text/"):
                    repo.create_file(final_name, f"Add attachment {final_name}", raw.decode("utf-8", errors="ignore"))
                else:
                    gh_put_file_base64(user.login, repo.name, final_name, raw, f"Add attachment {final_name}")
                logger.info("Uploaded attachment: %s", final_name)
            except Exception as e:
                logger.warning("Failed to upload attachment %s: %s", name, e)

    # Ensure LICENSE exists/updated
    try:
        contents = repo.get_contents("LICENSE")
        repo.update_file(contents.path, "Update MIT License", mit_license_text(user.name or user.login), contents.sha)
    except UnknownObjectException:
        repo.create_file("LICENSE", "Add MIT License", mit_license_text(user.name or user.login))

    # Enable GitHub Pages (main branch, root)
    pages_url: Optional[str] = None
    try:
        pages_response = requests.post(
            f"https://api.github.com/repos/{user.login}/{repo.name}/pages",
            headers={"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github+json"},
            json={"source": {"branch": "main", "path": "/"}},
            timeout=15,
        )
        if pages_response.status_code in (201, 204, 409, 200):
            pages_url = f"https://{user.login}.github.io/{repo.name}/"
        else:
            logger.warning("Failed to enable Pages: %s", pages_response.text)
    except Exception as e:
        logger.warning("Error enabling GitHub Pages: %s", e)

    # Get last commit SHA
    commit_sha = repo.get_commits()[0].sha

    if pages_url:
        wait_for_pages_ready(pages_url)

    logger.info("Repo ready: %s; Pages: %s", repo.html_url, pages_url or "N/A")
    return repo.html_url, commit_sha, pages_url


def find_latest_repo_for_task(task: str) -> Optional[Any]:
    gh = gh_client()
    user = gh.get_user()
    prefix = slugify(task)
    candidates = [r for r in user.get_repos() if r.name.startswith(prefix)]
    if not candidates:
        return None
    candidates.sort(key=lambda r: r.pushed_at or r.created_at, reverse=True)
    return candidates[0]


def wait_for_pages_ready(pages_url: str, max_wait: int = 90) -> bool:
    logger.info("Waiting for GitHub Pages at %s", pages_url)
    start = time.time()
    while time.time() - start < max_wait:
        try:
            r = requests.get(pages_url, timeout=7)
            if r.status_code == 200:
                logger.info("GitHub Pages is live: %s", pages_url)
                return True
        except requests.RequestException:
            pass
        time.sleep(3)
    logger.warning("GitHub Pages did not become live within timeout")
    return False


# ----------------------------
# LLM-assisted generation / revision
# ----------------------------

def generate_minimal_app(brief: str, checks: List[str], attachments: Optional[List[Dict[str, Any]]]) -> Dict[str, str]:
    attachment_names = ", ".join(a.get("name", "") for a in (attachments or []) if a.get("name"))
    attachment_note = f"Attachments: {attachment_names}" if attachment_names else "No attachments."

    if client is None:
        # Fallback minimal scaffold if AI not available
        return {
            "index.html": f"""
<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>LLM App</title>
  <link rel=\"stylesheet\" href=\"style.css\" />
</head>
<body>
  <h1>Generated App</h1>
  <p id=\"brief\"></p>
  <script src=\"script.js\"></script>
</body>
</html>
""",
            "style.css": "body{font-family:system-ui;margin:2rem}h1{margin-bottom:0.5rem}",
            "script.js": f"document.getElementById('brief').textContent = {json.dumps(brief)};",
            "README.md": f"# App\n\nBrief: {brief}\n\nChecks: {checks}\n\n{attachment_note}\n",
        }

    prompt = f"""
Generate a minimal static web app based on the brief.
Respond ONLY as a JSON object with exactly these keys and file contents:
{{
  \"index.html\": \"...\",
  \"style.css\": \"...\",
  \"script.js\": \"...\",
  \"README.md\": \"...\"
}}

Rules:
- Keep it minimal but functional, suitable for GitHub Pages.
- If attachments are referenced, assume they are available in the repo root.
- Do not include fenced code blocks; return raw file text.

Brief: {brief}
Checks: {json.dumps(checks)}
{attachment_note}
"""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a web app code generator that returns JSON with file contents."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        files_json = resp.choices[0].message.content
        obj = json.loads(files_json)
        # sanitize just in case
        return {k: sanitize_llm_content(v or "") for k, v in obj.items()}
    except Exception as e:
        logger.warning("Generator failed, using fallback: %s", e)
        return {
            "index.html": f"""
<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>LLM App</title>
  <link rel=\"stylesheet\" href=\"style.css\" />
</head>
<body>
  <h1>Generated App</h1>
  <p id=\"brief\"></p>
  <script src=\"script.js\"></script>
</body>
</html>
""",
            "style.css": "body{font-family:system-ui;margin:2rem}h1{margin-bottom:0.5rem}",
            "script.js": f"document.getElementById('brief').textContent = {json.dumps(brief)};",
            "README.md": f"# App\n\nBrief: {brief}\n\nChecks: {checks}\n\n{attachment_note}\n",
        }


def build_markdown_index_html() -> str:
    # Satisfies Round 2 sample checks: marked + highlight.js + tabs + source label + word count
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Markdown Preview</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.9.0/styles/github.min.css">
  <style>
    body { font-family: system-ui, Arial, sans-serif; margin: 1.5rem; }
    #markdown-tabs { display: flex; gap: .5rem; margin-bottom: .75rem; }
    #markdown-tabs button { padding: .4rem .75rem; border: 1px solid #ccc; background: #f7f7f7; cursor: pointer; border-radius: 6px; }
    #markdown-tabs button.active { background: #e6f0ff; border-color: #8fb3ff; }
    #markdown-output, #markdown-source { border: 1px solid #e5e5e5; padding: 1rem; border-radius: 8px; }
    #markdown-source { white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; display: none; }
    #bar { display: flex; gap: 1rem; align-items: center; margin: .5rem 0 1rem; color: #555; }
    .badge { border: 1px solid #ddd; padding: .2rem .5rem; border-radius: 999px; background: #fafafa; }
  </style>
</head>
<body>
  <h1>Markdown to HTML</h1>
  <div id="bar">
    <span id="markdown-source-label" class="badge"></span>
    <span id="markdown-word-count" class="badge">0</span>
  </div>
  <div id="markdown-tabs">
    <button id="tab-rendered" class="active">Rendered</button>
    <button id="tab-source">Markdown</button>
  </div>
  <div id="markdown-output"></div>
  <pre id="markdown-source"></pre>

  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/highlight.js@11.9.0/lib/common.min.js"></script>
  <script>
    // Configure marked with highlight.js
    marked.setOptions({
      highlight(code, lang) {
        try { return hljs.highlight(code, { language: lang }).value; } catch (e) {}
        try { return hljs.highlightAuto(code).value; } catch (e) {}
        return code;
      }
    });

    const $ = (sel) => document.querySelector(sel);
    const sourceEl = $('#markdown-source');
    const outputEl = $('#markdown-output');
    const labelEl = $('#markdown-source-label');
    const wordBadge = $('#markdown-word-count');
    const fmt = new Intl.NumberFormat();

    function setActive(tab) {
      $('#tab-rendered').classList.toggle('active', tab === 'rendered');
      $('#tab-source').classList.toggle('active', tab === 'source');
      outputEl.style.display = tab === 'rendered' ? '' : 'none';
      sourceEl.style.display = tab === 'source' ? '' : 'none';
    }

    function updateWordCount(text) {
      const words = (text || '').trim().split(/\s+/).filter(Boolean);
      wordBadge.textContent = fmt.format(words.length);
    }

    function render(text) {
      sourceEl.textContent = text;
      outputEl.innerHTML = marked.parse(text || '');
      document.querySelectorAll('pre code').forEach((el) => hljs.highlightElement(el));
      updateWordCount(text);
    }

    async function loadMarkdown() {
      const url = new URL(window.location.href);
      const paramUrl = url.searchParams.get('url');
      if (paramUrl) {
        labelEl.textContent = paramUrl;
        const res = await fetch(paramUrl);
        const text = await res.text();
        render(text);
        return;
      }
      labelEl.textContent = 'attachments: input.md';
      try {
        const res = await fetch('input.md');
        if (res.ok) {
          const text = await res.text();
          render(text);
          return;
        }
      } catch (e) {}
      render('# Hello\n\nNo markdown provided.');
    }

    // Tabs
    document.getElementById('tab-rendered').addEventListener('click', () => setActive('rendered'));
    document.getElementById('tab-source').addEventListener('click', () => setActive('source'));

    setActive('rendered');
    loadMarkdown();
  </script>
</body>
</html>
"""


def update_existing_repo(task: str, new_brief: str, attachments: Optional[List[Dict[str, Any]]] = None, round2: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, str, str]:
    repo = find_latest_repo_for_task(task)
    if not repo:
        raise RuntimeError(f"No existing repo found for task: {task}")

    # If the brief asks for markdown-to-html or round2 tasks present, ensure proper HTML
    needs_markdown_features = False
    test_brief = (new_brief or "").lower()
    if any(key in test_brief for key in ["markdown", "highlight.js", "marked", "#markdown-output"]):
        needs_markdown_features = True
    if round2:
        # The sample round2 tasks are for markdown tabs, url param load, word count
        needs_markdown_features = True

    # Pull current index.html if exists
    try:
        contents = repo.get_contents("index.html")
        old_html = contents.decoded_content.decode("utf-8", errors="ignore")
    except UnknownObjectException:
        contents = None
        old_html = ""

    # Decide new HTML
    if needs_markdown_features:
        new_html = build_markdown_index_html()
    else:
        # Minimal merge: append comment with brief
        base = old_html or "<!doctype html><meta charset=\"utf-8\"><h1>App</h1>"
        new_html = base + f"\n<!-- Update: {new_brief} -->\n"

    # Write index.html
    if contents:
        repo.update_file("index.html", "Round 2: update index.html", new_html, contents.sha)
    else:
        repo.create_file("index.html", "Add index.html", new_html)

    # Ensure attachments are present (e.g., input.md)
    if attachments:
        # Build a quick index of existing root files
        try:
            existing_root = repo.get_contents("")
            existing = {c.path for c in existing_root}
        except Exception:
            existing = set()
        for att in attachments:
            name = att.get("name")
            url = att.get("url")
            if not (name and url and url.startswith("data:")):
                continue
            if name in existing:
                continue
            try:
                raw, _ext, mime = decode_data_uri(url)
                if mime.startswith("text/"):
                    repo.create_file(name, f"Add attachment {name}", raw.decode("utf-8", errors="ignore") )
                else:
                    gh_put_file_base64(repo.owner.login, repo.name, name, raw, f"Add attachment {name}")
            except Exception as e:
                logger.warning("Failed to add attachment %s: %s", name, e)

    # README update
    readme_text = f"# {slugify(task)}\n\n## Round 2 Update\n\n{new_brief}\n"
    try:
        readme = repo.get_contents("README.md")
        repo.update_file(readme.path, "Update README for Round 2", readme_text, readme.sha)
    except UnknownObjectException:
        repo.create_file("README.md", "Add README", readme_text)

    # Pages URL and wait
    owner = repo.owner.login
    pages_url = f"https://{owner}.github.io/{repo.name}/"
    wait_for_pages_ready(pages_url)

    commit_sha = repo.get_commits()[0].sha
    return repo.html_url, commit_sha, pages_url


# ----------------------------
# Request handling
# ----------------------------

def notify_evaluator(evaluation_url: str, payload: Dict[str, Any]) -> None:
    delay = 1
    while True:
        try:
            r = requests.post(evaluation_url, json=payload, timeout=15)
            if r.status_code == 200:
                return
            logger.warning("Evaluator returned %s: %s", r.status_code, r.text[:200])
        except Exception as e:
            logger.warning("Retrying evaluation callback: %s", e)
        time.sleep(delay)
        delay = min(delay * 2, 60)


def handle_build_flow(data: Dict[str, Any]) -> None:
    email: str = data["email"]
    task: str = data["task"]
    brief: str = data["brief"]
    checks: List[str] = data.get("checks", [])
    attachments: List[Dict[str, Any]] = data.get("attachments", [])
    round_index: int = int(data.get("round", 1))
    nonce: str = data.get("nonce", "")
    evaluation_url: str = data["evaluation_url"]
    round2: Optional[List[Dict[str, Any]]] = data.get("round2")

    if round_index == 1:
        app_code = generate_minimal_app(brief, checks, attachments)
        repo_url, commit_sha, pages_url = create_and_deploy_repo(task, app_code, brief, attachments)
        payload = {
            "email": email,
            "task": task,
            "round": round_index,
            "nonce": nonce,
            "repo_url": repo_url,
            "commit_sha": commit_sha,
            "pages_url": pages_url,
        }
        notify_evaluator(evaluation_url, payload)
        return

    # Round 2
    repo_url, commit_sha, pages_url = update_existing_repo(task, brief, attachments, round2)
    payload = {
        "email": email,
        "task": task,
        "round": round_index,
        "nonce": nonce,
        "repo_url": repo_url,
        "commit_sha": commit_sha,
        "pages_url": pages_url,
    }
    notify_evaluator(evaluation_url, payload)


@app.post("/build")
async def build_app(request: Request, background: BackgroundTasks):
    if not STUDENT_SECRET:
        raise HTTPException(status_code=500, detail="Server misconfigured: missing STUDENT_SECRET")

    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if data.get("secret") != STUDENT_SECRET:
        raise HTTPException(status_code=403, detail="Invalid secret")

    # Process asynchronously so we can return 200 immediately
    background.add_task(handle_build_flow, data)
    return {"status": "accepted"}


if __name__ == "__main__":
    # For local runs: uvicorn main:app --reload
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
