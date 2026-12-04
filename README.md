# Running NVIDIA Nemotron 3.5 Locally on a DGX Spark

A step-by-step guide to installing **Nemotron 3.5 Bolt (74B)** on an NVIDIA DGX Spark using **Ollama**. Afterwards you can chat with it, call it from your own code, and even use it as the model inside Claude Code. Everything runs on your own machine, and it keeps working without internet once it's installed.

> **Time needed:** about 30–60 minutes, mostly waiting for the ~24 GB download.
> **Skill level:** you can type commands into a terminal.

---

## Contents

1. [What you'll end up with](#1-what-youll-end-up-with)
   - [Installed version details](#installed-version-details)
2. [Requirements](#2-requirements)
3. [Step 1: Check your system](#step-1-check-your-system)
4. [Step 2: Install or upgrade Ollama](#step-2-install-or-upgrade-ollama)
5. [Step 3: Download Nemotron 3.5](#step-3-download-nemotron-35)
6. [Step 4: Verify the installation](#step-4-verify-the-installation)
7. [Step 5: Start using it](#step-5-start-using-it)
8. [Optional: Web chat interface (Open WebUI)](#optional-web-chat-interface-open-webui)
9. [Optional: Use Nemotron inside Claude Code](#optional-use-nemotron-inside-claude-code)
10. [Optional: Keep the model loaded](#optional-keep-the-model-loaded)
11. [Troubleshooting](#troubleshooting)
12. [Quick reference](#quick-reference)

---

## 1. What you'll end up with

| Item | Details |
|---|---|
| **Model** | `nemotron-3.5-bolt:latest`, 74B parameters, mixture-of-experts with ~9B active |
| **Download size** | ~24 GB (22 GB main model + ~1.7 GB vision part + small files) |
| **Context window** | 262,144 tokens (256K) |
| **Capabilities** | Text, **vision** (it can read images), **tool calling**, **thinking mode** |
| **Speed on DGX Spark** | ~50 tokens/s generation, ~180–260 tokens/s prompt reading (measured) |
| **Memory use** | ~25 GB of the Spark's ~121 GB unified memory |

> ℹ️ **About the size.** Ollama's default download is compressed to about 2 bits per weight (`IQ2_XXS`), which is how a 74B model fits in 24 GB. It works well for most tasks, but on very precise technical work it can make more mistakes than the full-precision model.

### Installed version details

The exact build used for this guide, as reported by `ollama show nemotron-3.5-bolt`:

**Identity**

| Field | Value |
|---|---|
| Ollama name | `nemotron-3.5-bolt:latest` |
| Exact tag | `nemotron-3.5-bolt:74b-a9b-iq2` (the same file as `:latest` and `:74b-a9b`) |
| Model ID | `d6d3deeca271` |
| File format | GGUF, run by Ollama's llama.cpp engine |
| Size on disk | 24 GB |
| Minimum Ollama version | 0.40.5 |
| License | OpenMDW License Agreement, version 1.1 (OpenMDW-1.1) |

**Architecture**

| Field | Value |
|---|---|
| Architecture | `nemotron_h_moe`, a hybrid Mamba-2 + attention mixture-of-experts |
| Total parameters | 74.0B (74,042,720,848) |
| Active parameters | ~9B per token |
| Layers | 88 |
| Experts | 496 routed experts + 1 shared expert; 9 routed experts used per token |
| Embedding size | 4,096 |
| Vocabulary | 131,072 tokens |
| Context window | 262,144 tokens (256K) |
| Quantization | `IQ2_XXS` (~2 bits per weight) |

**Vision**

| Field | Value |
|---|---|
| Projector | CLIP vision encoder, 842M parameters |

**Built-in features and defaults**

| Field | Value |
|---|---|
| Capabilities | completion, vision, tools, thinking |
| Thinking levels | `false`, `true`, `medium` (default: `true`) |
| Speculative decoding | Built-in draft model (DFlash) that guesses up to 7 tokens ahead to speed up generation |
| Default sampling | `temperature 1`, `top_p 0.95` |

> 💡 **Getting this exact version.** `latest` can point to a newer build in the future. To install this exact version, use the specific tag and check that the ID matches `d6d3deeca271`:
> ```bash
> ollama pull nemotron-3.5-bolt:74b-a9b-iq2
> ollama list | grep nemotron-3.5-bolt
> ```

---

## 2. Requirements

- **NVIDIA DGX Spark** (GB10 Grace Blackwell, ARM64 / `aarch64`)
- **At least 30 GB of free disk space**
- **Internet connection** for the install and download only
- **sudo (admin) password** to install or upgrade Ollama
- **Ollama version 0.40.5 or newer.** Older versions will refuse to download Nemotron 3.5.

---

## Step 1: Check your system

Open a terminal (**Ctrl + Alt + T**) and run:

```bash
uname -m                 # should print: aarch64
nvidia-smi               # should list: NVIDIA GB10
free -h                  # total memory, should be ~121Gi
df -h ~                  # free disk space, need 30G+
ollama --version         # shows the Ollama version, if installed
```

**What to look for:**

- ✅ `NVIDIA GB10` appears in `nvidia-smi`, so the GPU driver is working.
- ✅ `Avail` disk space is above 30 GB.
- ⚠️ If `ollama --version` shows a version **below 0.40.5**, or says *command not found*, do Step 2.
- ✅ If it shows 0.40.5 or newer, skip to Step 3.

---

## Step 2: Install or upgrade Ollama

The same command installs Ollama fresh or upgrades an existing install in place. **Your existing models are kept.**

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

It will ask for your **sudo password**. Then confirm:

```bash
ollama --version                 # should now be 0.40.5 or newer
systemctl is-active ollama       # should print: active
ollama list                      # your previously installed models should still be listed
```

> ⚠️ **Run this in a normal terminal window.** Tools that run commands for you without an interactive terminal (for example the `!` prefix inside Claude Code) can't type the sudo password and fail with:
> `sudo: a terminal is required to read the password`
> This failure is harmless, since nothing is changed. Just rerun the command in a regular terminal.

---

## Step 3: Download Nemotron 3.5

```bash
ollama pull nemotron-3.5-bolt
```

You'll see progress bars. It downloads several files:

| File | Approx. size | What it is |
|---|---|---|
| Main model weights | 22 GB | The language model itself |
| Projector | ~1.7 GB | The vision part |
| Small files | < 1 GB | Draft model for faster generation, template, settings |

It finishes with:

```
verifying sha256 digest
writing manifest
success
```

**Download tips:**

- ⏱️ At ~6–7 MB/s, the download takes about **50–60 minutes**.
- 🔁 **Interrupted? Just rerun the same command.** It resumes where it stopped instead of starting over.
- ⚠️ Messages like `part 3 attempt 0 failed: unexpected EOF, retrying` or `part 8 stalled; retrying` are **normal on a busy network**. Ollama retries automatically.
- ⚠️ **Don't judge progress by file size on disk.** Ollama creates the file at its full final size (22 GB) immediately and fills it in as it downloads. To see the real progress, use `du` instead of `ls`:
  ```bash
  sudo du -sh /usr/share/ollama/.ollama/models/blobs/*-partial
  ```

---

## Step 4: Verify the installation

### 4a. Confirm the model is installed

```bash
ollama list
```

Expected output, similar to:

```
NAME                        ID              SIZE     MODIFIED
nemotron-3.5-bolt:latest    d6d3deeca271    24 GB    2 minutes ago
```

### 4b. Inspect the model

```bash
ollama show nemotron-3.5-bolt
```

You should see `architecture nemotron_h_moe`, `parameters 74.0B`, and capabilities **completion, vision, tools, thinking**.

### 4c. Run a test prompt

```bash
ollama run nemotron-3.5-bolt --think=false --verbose "In two sentences, what is a disc brake caliper?"
```

> 🐢 **The first prompt is slow; that's expected.** The first run loads ~24 GB into memory and warms up the GPU. In testing, the first reply took ~75 seconds at ~2.5 tokens/s. **Later replies run at ~50 tokens/s.**

### 4d. Confirm it is running on the GPU

Right after a prompt, run:

```bash
ollama ps
```

The `PROCESSOR` column should say **`100% GPU`**.

### 4e. Measure warm speed (optional)

```bash
curl -s http://localhost:11434/api/generate -d '{
  "model": "nemotron-3.5-bolt",
  "prompt": "Write a short paragraph about why brakes matter for car safety.",
  "stream": false,
  "think": false
}' | python3 -c 'import json,sys; d=json.load(sys.stdin); print("generation: %.1f tokens/s" % (d["eval_count"]/(d["eval_duration"]/1e9)))'
```

Expect roughly **50 tokens/s**.

---

## Step 5: Start using it

### Option A: Chat in the terminal

```bash
ollama run nemotron-3.5-bolt
```

Useful commands inside the chat:

| Command | What it does |
|---|---|
| `/set nothink` | Turn off thinking mode for faster, direct answers |
| `/set think` | Turn thinking mode back on (better for hard problems) |
| `/clear` | Start a fresh conversation |
| `/bye` | Exit |

> 💡 **Thinking mode is ON by default.** The model reasons step by step before answering. That gives better answers on hard questions but takes longer.

**Ask about an image** by including its file path in your message:

```
>>> What do you see in this picture? /home/you/Pictures/part.jpg
```

### Option B: Call it from your own programs

Ollama runs a local API server at **`http://localhost:11434`**. It speaks three formats:

| API style | Endpoint | Use with |
|---|---|---|
| Ollama native | `/api/generate`, `/api/chat` | `curl`, the `ollama` Python package |
| OpenAI-compatible | `/v1/chat/completions` | Any OpenAI SDK or tool |
| Anthropic-compatible | `/v1/messages` | Anthropic SDK, Claude Code |

**Python example (OpenAI-compatible):**

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # the key can be any text

reply = client.chat.completions.create(
    model="nemotron-3.5-bolt",
    messages=[{"role": "user", "content": "Explain brake fade in simple terms."}],
)
print(reply.choices[0].message.content)
```

**curl example:**

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "nemotron-3.5-bolt",
  "messages": [{"role": "user", "content": "Hello!"}],
  "stream": false
}'
```

### Option C: Chat in a web page

For a ChatGPT-style chat page in your browser, see [Optional: Web chat interface (Open WebUI)](#optional-web-chat-interface-open-webui) below.

---

## Optional: Web chat interface (Open WebUI)

**Open WebUI** is a free, ChatGPT-style chat page that connects to Ollama. You get saved chat history, image uploads, a model picker, and the model's visible "thinking", all running on your own machine.

```
Browser (http://localhost:3000)  →  Open WebUI (Docker)  →  Ollama (localhost:11434)  →  Nemotron 3.5
```

### Step 1: Install and start Open WebUI

Docker comes preinstalled on the DGX Spark. Paste this as **one command** in a terminal:

```bash
docker run -d --name open-webui --network=host \
  -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  -e HOST=127.0.0.1 -e PORT=3000 \
  -v open-webui:/app/backend/data \
  --restart unless-stopped \
  ghcr.io/open-webui/open-webui:main
```

What each setting does:

| Setting | Purpose |
|---|---|
| `--network=host` + `OLLAMA_BASE_URL=http://127.0.0.1:11434` | Lets Open WebUI reach Ollama, which by default only accepts connections from this machine |
| `HOST=127.0.0.1` | 🔒 **Makes the chat page reachable from this computer only**, not by others on your network |
| `PORT=3000` | The page is served at `http://localhost:3000` |
| `-v open-webui:/app/backend/data` | Saves your accounts, chats, and settings so they survive restarts and updates |
| `--restart unless-stopped` | Starts it automatically after a reboot |

> ⏱️ **The first run takes about 5 minutes** to download Open WebUI (a few GB). The command returns to the prompt once it finishes. Follow the startup with:
> ```bash
> docker logs -f open-webui      # Ctrl + C to stop watching
> ```

> ⚠️ **Run it yourself in a regular terminal.** AI coding tools such as Claude Code may block themselves from starting a new background service on your behalf.

### Step 2: Check that it's running

```bash
docker ps --filter name=open-webui --format '{{.Names}}: {{.Status}}'
```

Wait until it shows **`(healthy)`**. For the first minute or two it may show `(health: starting)` or even `(unhealthy)` while the app loads. That's normal, and it changes to `(healthy)` on its own.

Optionally, confirm Open WebUI can see your models:

```bash
docker exec open-webui curl -s http://127.0.0.1:11434/api/tags | python3 -c 'import json,sys; print([m["name"] for m in json.load(sys.stdin)["models"]])'
```

`nemotron-3.5-bolt:latest` should be in the list.

### Step 3: Open the chat page and create your account

1. Open Firefox and go to **http://localhost:3000**.
2. Click **Get started** and create an account.
   - The **first account becomes the admin**.
   - The account is stored **only on this machine**; nothing is sent to an outside service.
3. Pick **`nemotron-3.5-bolt:latest`** from the model dropdown at the top left.
4. Start chatting.

### Tips

- 🐢 **The first message is slow.** It can take 30–60 s while Nemotron loads into memory, and again after 5 minutes without use. To avoid that, see [Keep the model loaded](#optional-keep-the-model-loaded).
- 🧠 **Thinking:** Nemotron's reasoning appears in a collapsible section above each answer.
- 🖼️ **Images:** attach a picture with the **+** button in the message box and ask about it.
- ⭐ **Default model:** you can set Nemotron as the default in the model selector so new chats start with it.
- 🔁 **After a reboot**, Open WebUI starts automatically, so just open the page.

### Managing Open WebUI

| Task | Command |
|---|---|
| Stop it | `docker stop open-webui` |
| Start it again | `docker start open-webui` |
| See its logs | `docker logs -f open-webui` |
| **Update** to a newer version | `docker pull ghcr.io/open-webui/open-webui:main`, then `docker rm -f open-webui`, then rerun the Step 1 command (chats and accounts are kept) |
| **Remove completely** (deletes chats and accounts) | `docker rm -f open-webui && docker volume rm open-webui` |

> 🔒 **Want to use it from another computer on your network?** Change `HOST=127.0.0.1` to `HOST=0.0.0.0`, then open `http://<spark-ip-address>:3000` from the other computer. Only do this on a network you trust, and use a strong admin password, because anyone who can reach the page can try to sign in.

---

## Optional: Use Nemotron inside Claude Code

Claude Code can use Nemotron as its model instead of Claude, so your code and prompts stay on your machine.

**Easiest way:**

```bash
ollama launch claude --model nemotron-3.5-bolt
```

**Manual way (equivalent):**

```bash
ANTHROPIC_BASE_URL=http://localhost:11434 \
ANTHROPIC_AUTH_TOKEN=ollama \
ANTHROPIC_API_KEY="" \
claude --model nemotron-3.5-bolt
```

Only that session uses Nemotron. Running plain `claude` still uses Claude as normal.

### Offline use

Once installed, this setup can work **without internet**, because the model, Ollama, and Claude Code all run locally. To stop Claude Code from trying to reach online services in the background (usage statistics, error reports, update checks), set this first:

```bash
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
ollama launch claude --model nemotron-3.5-bolt
```

**What won't work offline:** web search and fetching web pages, plus updates to Claude Code and Ollama.

> ✅ **Test it before you rely on it.** Disconnect **all** networks (Wi-Fi **and** Ethernet), start the command above, and ask it to read and summarize a file.

### What to expect

| ✅ Good at | ⚠️ Weaker at |
|---|---|
| Private and confidential code (nothing leaves the machine) | Long, multi-step agent tasks |
| Free to run, works offline | Using tools reliably (file edits, commands) compared with Claude |
| Simple edits, explanations, Q&A | Very precise work, because of the 2-bit compression |

**Tip:** review edits made by a local model more carefully. Use Nemotron for confidential or offline work, and Claude for complex tasks.

---

## Optional: Keep the model loaded

By default Ollama **unloads the model after 5 minutes of inactivity**. The next prompt then takes ~30–60 s to reload it. To keep it loaded longer:

**For a single request:** add `"keep_alive": "1h"` (or `-1` for forever) to the API request.

**For all requests (permanent):**

```bash
sudo systemctl edit ollama
```

Add these lines in the editor, then save and exit:

```ini
[Service]
Environment="OLLAMA_KEEP_ALIVE=1h"
```

Apply the change:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

---

## Troubleshooting

### ❌ "This model requires a newer version of Ollama"

```
ollama version is 0.18.2
Please download the latest version at: https://ollama.com/download
```

**Fix:** your Ollama is too old. Do [Step 2](#step-2-install-or-upgrade-ollama), then pull again.

### ❌ `sudo: a terminal is required to read the password`

**Fix:** run the install command in a regular terminal window, not through an automated tool or Claude Code's `!` prefix.

### ⏳ Download looks stuck

1. Check whether it's really stuck by measuring the actual bytes twice, 30 seconds apart:
   ```bash
   sudo du -sh /usr/share/ollama/.ollama/models/blobs/*-partial
   ```
2. Check the logs for retries:
   ```bash
   journalctl -u ollama --since "15 min ago" | grep download
   ```
3. If nothing has moved for several minutes, press **Ctrl + C** and run `ollama pull nemotron-3.5-bolt` again. It resumes from where it stopped.

### 🐢 Very slow responses (~2 tokens/s)

- **First prompt after loading?** That's normal warm-up. Try a second prompt.
- **Still slow?** Run `ollama ps` and check that `PROCESSOR` says `100% GPU`.
- Check the GPU is being used: `nvidia-smi` should show high utilization while the model generates.

### ℹ️ Log message: "skipping CUDA device — compute capability not in compiled architectures"

**This is harmless.** It comes from Ollama's older CUDA 12 libraries, which don't support the GB10. Ollama automatically uses its **CUDA 13** libraries instead. Look for this line in the logs to confirm:

```
inference compute ... library=CUDA compute=12.1 name=CUDA0 description="NVIDIA GB10" libdirs=ollama,cuda_v13
```

### 📋 Where are the logs?

```bash
journalctl -u ollama -f          # live logs (Ctrl + C to stop)
```

---

## Quick reference

```bash
# Install or upgrade Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Download the model
ollama pull nemotron-3.5-bolt

# Chat
ollama run nemotron-3.5-bolt

# One-off question, no thinking
ollama run nemotron-3.5-bolt --think=false "Your question here"

# Manage models
ollama list                      # installed models
ollama ps                        # models currently loaded in memory
ollama show nemotron-3.5-bolt    # model details
ollama stop nemotron-3.5-bolt    # unload from memory now
ollama rm nemotron-3.5-bolt      # delete the model (frees ~24 GB)

# Use inside Claude Code
ollama launch claude --model nemotron-3.5-bolt

# Web chat (Open WebUI): open http://localhost:3000
docker start open-webui          # start
docker stop open-webui           # stop
docker logs -f open-webui        # logs

# Service control
systemctl status ollama
sudo systemctl restart ollama
journalctl -u ollama -f
```

### Other Nemotron 3.5 sizes

| Model | Command | Size | Notes |
|---|---|---|---|
| Bolt 74B-A9B *(this guide)* | `ollama pull nemotron-3.5-bolt` | ~24 GB | Best general choice on a Spark |
| Bolt E4B | `ollama pull nemotron-3.5-bolt:e4b` | ~7–8 GB | Small and very fast, 128K context |
| Lightning 30B-A3B | `ollama pull nemotron-3.5-lightning:30b` | ~19–25 GB | Fast, aimed at agent and tool use |

*Sizes for the other variants come from the Ollama library and third-party guides and haven't been tested on a Spark.*

---

## Tested configuration

| Component | Version |
|---|---|
| Hardware | NVIDIA DGX Spark (GB10, 128 GB unified memory) |
| OS kernel | Linux 6.17 (NVIDIA), aarch64 |
| NVIDIA driver / CUDA | 580.142 / 13.0 |
| Ollama | 0.40.21 |
| Model | `nemotron-3.5-bolt:latest` (ID `d6d3deeca271`) |
| Tested on | December 2026 |
