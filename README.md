# UncensoredAI — Private Kaggle T4 × 2 Chatbot (`ai.mydomain.com`)

A single-user, private AI chatbot powered by **`kiwi_kiwi/Qwen3.8-abliterated-27b:q4k`** running on **free Kaggle T4 × 2 GPUs (32 GB VRAM, 30 hrs/week)**, tunneled through **Cloudflare**, with persistent chats & cross-chat long-term memory in **MongoDB Atlas**.

---

## How It Works (Why You Need Two Pieces)

If the chat UI lived *only* inside Kaggle, visiting `ai.mydomain.com` while Kaggle is off would fail with a 502 error — it could never wake the notebook.

Instead, this project splits into two ultra-clean pieces:

1. **Always-On Control Plane + Chat UI (`ai.mydomain.com`)** — Tiny FastAPI server deployed on a free host (Render / Railway / Fly.io / VPS):
   - Shows a private login gate (Kaggle **never** starts until you sign in).
   - Stores all chats, messages, rolling summaries, and long-term memories in **MongoDB Atlas**.
   - Automatically wakes your Kaggle T4 × 2 notebook after you log in.
   - Sends a heartbeat every 20 seconds while your tab is open.
   - When you close the last tab, `navigator.sendBeacon` starts a grace countdown (default **90s**, so page refreshes never kill the GPU), then shuts Kaggle down cleanly.
2. **On-Demand Kaggle GPU Worker (`llm.mydomain.com` via Cloudflare Tunnel)** — `kaggle_worker/worker.py`:
   - Runs **Ollama** strictly on `127.0.0.1:11434` (never exposed publicly).
   - Pulls `kiwi_kiwi/Qwen3.8-abliterated-27b:q4k` into `/tmp/ollama_models` (avoids the 20 GB `/kaggle/working` limit!) and splits layers across **both T4 GPUs (32 GB VRAM)**.
   - Exposes only an **authenticated FastAPI shim** through Cloudflare Tunnel (`Authorization: Bearer <WORKER_SHARED_SECRET>` required on every route).
   - Has an independent **idle watchdog** (`IDLE_TIMEOUT_SECONDS = 300s`): even if your web host sleeps, Kaggle shuts itself down automatically and stops consuming your 30h/week quota.

```
You → https://ai.mydomain.com (Login + optional Cloudflare Access)
         │
         ▼
   Control Plane (Render/Railway/Docker) ──── MongoDB Atlas (chats, summaries, memories)
         │
         ├── Start: POST https://www.kaggle.com/api/v1/kernels/push (NvidiaTeslaT4)
         └── Chat / Heartbeat / Shutdown (Bearer secret)
                 │
                 ▼
         Cloudflare Tunnel (https://llm.mydomain.com)
                 │
                 ▼
         Kaggle T4 × 2 (32 GB VRAM) → Auth Shim → Ollama (127.0.0.1)
```

---

## Model Choice for Kaggle GPUs

| Kaggle GPU | VRAM | Recommended Ollama Tag | Notes |
| --- | --- | --- | --- |
| **T4 × 2** (Default) | **32 GB** | `kiwi_kiwi/Qwen3.8-abliterated-27b:q4k` | ~18 GB weights + ~0.9 GB projector. Fits cleanly in dual T4 VRAM with room for 8k–16k context. |
| T4 × 2 (more context) | 32 GB | `kiwi_kiwi/Qwen3.8-abliterated-27b:q3k` | ~14 GB, leaves even more VRAM for long chats. |
| P100 (fallback) | 16 GB | `kiwi_kiwi/qwen3.8-abliterated-9b:q4k` | ~5.8 GB, very fast on a single P100. |

> **First cold start:** ~3–5 minutes (VM boot + install Ollama & `cloudflared` + download ~19 GB + VRAM warmup). Live progress shows right in the chat header.

---

## Step-by-Step Deployment Guide

### Step 1 — Generate Your Secrets

Run the helper script on any machine with Python 3 (or inside Google Colab / Kaggle / Replit if you don't have Python locally):

```bash
python scripts/generate_secrets.py
```

It outputs:
- `OWNER_PASSWORD_HASH` (scrypt hash — plaintext password is never stored)
- `SESSION_SECRET` (signs & hashes session cookies)
- `WORKER_SHARED_SECRET` (shared bearer token between Control Plane and Kaggle worker)
- A ready-to-save `secrets.json` block for Kaggle.

---

### Step 2 — Set Up MongoDB Atlas (Free M0)

1. Go to [MongoDB Atlas](https://www.mongodb.com/atlas) → create a free **M0** cluster.
2. Under **Database Access**, create a database user with a strong password (read/write access to any database).
3. Under **Network Access**, add `0.0.0.0/0` (needed because free hosts like Render/Railway use dynamic outbound IPs).
4. Click **Connect → Drivers → Python** and copy your connection string:
   ```
   mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/?retryWrites=true&w=majority
   ```
   This is your `MONGODB_URI`. Indexes are created automatically on startup.

---

### Step 3 — Set Up Cloudflare Tunnel (`llm.mydomain.com`)

You have two options:

#### Option A — Named Tunnel (Recommended, stable URL)
1. Ensure `mydomain.com` is on Cloudflare DNS.
2. Open **Cloudflare Zero Trust Dashboard → Networks → Tunnels → Create a tunnel**.
3. Choose **Cloudflared**, name it `kaggle-ai-worker`, and copy the tunnel **token** (`eyJ...` from the install command).
4. Go to the **Public Hostname** tab → **Add a public hostname**:
   - **Subdomain:** `llm` (or `gpu`)
   - **Domain:** `mydomain.com`
   - **Service Type:** `HTTP`
   - **URL:** `127.0.0.1:8080`
5. Save! Your worker URL is `https://llm.mydomain.com`.

#### Option B — Quick Tunnel (Zero tunnel setup)
Leave `CLOUDFLARE_TUNNEL_TOKEN` and `WORKER_PUBLIC_URL` blank. When Kaggle starts, `worker.py` opens an ephemeral `https://*.trycloudflare.com` tunnel and securely registers it with your Control Plane via `POST /api/worker/register`.

---

### Step 4 — Create Your Private Kaggle Secrets Dataset & API Key

> **Why a private dataset instead of Kaggle UI Secrets?**  
> Kaggle's `kernels push` API does **not** attach UI `UserSecretsClient` secrets to batch runs. Storing `secrets.json` in a **private Kaggle Dataset** (attached via `datasetDataSources`) keeps credentials out of your code and works reliably on every auto-start.

1. Make sure your Kaggle account is **phone-verified** (required for free T4 × 2 GPUs).
2. Create a file named `secrets.json` using the JSON printed in Step 1:
   ```json
   {
     "CONTROL_PLANE_URL": "https://ai.mydomain.com",
     "WORKER_SHARED_SECRET": "<SAME_VALUE_AS_CONTROL_PLANE>",
     "CLOUDFLARE_TUNNEL_TOKEN": "<YOUR_TUNNEL_TOKEN_OR_EMPTY>",
     "WORKER_PUBLIC_URL": "https://llm.mydomain.com",
     "OLLAMA_MODEL": "kiwi_kiwi/Qwen3.8-abliterated-27b:q4k",
     "OLLAMA_NUM_CTX": 8192,
     "IDLE_TIMEOUT_SECONDS": 120
   }
   ```
3. On Kaggle: **Datasets → New Dataset** → upload `secrets.json` → set visibility to **Private** → title it `uncensored-ai-secrets`.
   - Note the slug shown in the URL: `<your-kaggle-username>/uncensored-ai-secrets`.
   - This is your `KAGGLE_SECRETS_DATASET`.
4. Create your API key in **Kaggle → Settings → API → Create New Token** (gives you `kaggle.json` with `username` + `key`, or a Bearer token).
   - Set `KAGGLE_USERNAME` + `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`).
   - Pick a private kernel slug, e.g. `<your-kaggle-username>/uncensored-ai-worker` — this is `KAGGLE_KERNEL_SLUG`.

---

### Step 5 — Deploy the Control Plane + Chat UI

Push this folder to a **private GitHub repository** (`.gitignore` already excludes `.env`, `secrets.json`, and `kaggle.json`).

#### Option 1 — Deploy on Vercel (Free, Recommended)
This project includes [vercel.json](vercel.json) (`maxDuration: 300`, `includeFiles: "kaggle_worker/**"`) and automatically switches to **serverless mode** when `VERCEL=1` is detected:
- MongoDB Atlas connects lazily and reuses pooled connections (`maxPoolSize=5`) across warm invocations.
- Login auto-start (`POST /api/auth/login`), worker heartbeats, and Kaggle status polling run inline (no dropped `asyncio.create_task` loops).
- Post-reply memory extraction & rolling summaries run via FastAPI `BackgroundTasks`.
- When you close the last tab, heartbeats stop and **Kaggle's own idle watchdog** (`IDLE_TIMEOUT_SECONDS`, set to **`120`** in `secrets.json`) cleanly terminates the notebook ~2 minutes later to stop your 30h/week quota.

Steps:
1. Go to [Vercel](https://vercel.com) → **Add New → Project** → import your private GitHub repo.
2. Framework preset: **FastAPI** (or leave auto-detected — `vercel.json` routes everything to `app/main.py`).
3. Add the environment variables from `.env.example`:
   - `OWNER_USERNAME` (e.g. `admin`)
   - `OWNER_PASSWORD_HASH`, `SESSION_SECRET`, `WORKER_SHARED_SECRET`
   - `COOKIE_SECURE` = `true`
   - `APP_BASE_URL` = `https://ai.mydomain.com`
   - `WORKER_PUBLIC_URL` = `https://llm.mydomain.com` (leave empty for Quick Tunnel)
   - `MONGODB_URI`
   - `KAGGLE_USERNAME`, `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`)
   - `KAGGLE_KERNEL_SLUG` = `<you>/uncensored-ai-worker`
   - `KAGGLE_SECRETS_DATASET` = `<you>/uncensored-ai-secrets`
   - `KAGGLE_MACHINE_SHAPE` = `NvidiaTeslaT4`
   - `WORKER_IDLE_TIMEOUT_SECONDS` = `120`
4. Click **Deploy**!

#### Option 2 — Deploy on Render (Free persistent host)
1. In Render: **New → Web Service** (or Blueprint using `render.yaml`) → connect your private repo.
2. Fill in the same environment variables from `.env.example`.
3. Deploy! (Runs the background 90s tab-close countdown loop directly.)

#### Option 3 — Deploy with Docker (Railway / Fly.io / VPS)
```bash
docker build -t uncensored-ai .
docker run -d --env-file .env -p 8000:8000 --name uncensored-ai uncensored-ai
```

---

### Step 6 — Connect `ai.mydomain.com` (and Lock It Down!)

1. In Render/Railway/Fly, add custom domain `ai.mydomain.com`.
2. In **Cloudflare DNS**, add the `CNAME` record pointing `ai` to your host URL (Proxied orange cloud ON, SSL mode **Full (strict)**).
3. *(Strongly recommended extra lock)* In **Cloudflare Zero Trust → Access → Applications → Add an application → Self-hosted**:
   - Domain: `ai.mydomain.com`
   - Policy: **Allow** only your exact email address (One-Time PIN or GitHub login).
   - Set `CF_ACCESS_ALLOWED_EMAIL=you@example.com` in your Control Plane env vars.
   - Now nobody can even reach your login screen without passing Cloudflare Access first!

---

### Step 7 — First Run & Daily Usage

1. Visit `https://ai.mydomain.com` and sign in.
2. After login, your Control Plane automatically triggers `kaggle kernels push` with **T4 × 2 (`NvidiaTeslaT4`)**.
3. Watch the status pill in the top bar:
   - `Queued` → `Starting` → `Downloading (0–100%)` → `Loading` → **`Online`**.
4. Chat naturally!
   - Conversations, pinned items, rolling summaries, and extracted **long-term memories** save in MongoDB Atlas.
   - Click **Memories** in the sidebar to inspect, add, edit, or delete remembered facts — or click **+ Extract memories** after any chat.
   - Qwen 3.x `<think>...</think>` reasoning blocks appear cleanly in collapsible drawers.
5. **Close the tab when you're done:**
   - The app immediately fires a shutdown countdown (default **90s** grace so refreshes don't interrupt you).
   - Once the grace expires, the Control Plane hits `/shutdown` on the Kaggle shim and the notebook exits cleanly — **stopping your 30h/week quota immediately**.
   - You can also click **Stop GPU** in the top bar at any time for an instant stop.

---

## Troubleshooting

- **Kaggle push says `403` / GPU not allowed:** Confirm your Kaggle account has completed phone verification and still has weekly GPU quota left.
- **`secrets.json` not found in Kaggle logs:** Check that `KAGGLE_SECRETS_DATASET` matches `<username>/<dataset-slug>` exactly and the file inside is named `secrets.json`.
- **Worker stuck on `Queued` or `Starting`:** Open your private notebook `<username>/uncensored-ai-worker` on Kaggle → **Versions → Logs** to see exact live output from `worker.py`.
- **Quick Tunnel URL not registering:** Make sure `CONTROL_PLANE_URL` in `secrets.json` is reachable from the public internet over HTTPS (e.g. `https://ai.mydomain.com`) and **not** blocked by Cloudflare Access on `/api/worker/*` (if you enable Cloudflare Access on `ai.mydomain.com`, add a Bypass policy for paths `/api/worker/*` — those routes are still locked by `WORKER_SHARED_SECRET` Bearer auth!).
