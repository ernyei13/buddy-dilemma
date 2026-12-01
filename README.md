# Robot Dilemma: a Prisoner's Dilemma HRI study

DD2413 Social Robotics (KTH), project and Lab 1.

A participant **talks with a social robot (Misty II or Buddy)** until they are ready to decide.
Then both secretly vote **Cooperate** or **Defect** within 10 seconds, and the screen shows the
result. This repeats for 8 rounds.

- The robot listens (local speech recognition) and answers (local LLM).
- It watches the person's **facial expression** (webcam) and adapts what it says and shows.

**Everything runs locally on the laptop.** There are no cloud APIs and no API keys. After the
models are downloaded once, it works offline. The one optional exception: a copy of the data
log can go to a Google Sheet (see [Data](#data)).

| Part | Runs on | Tool |
|---|---|---|
| Facial expression | browser, laptop GPU/CPU | MediaPipe Face Landmarker |
| Speech to text | laptop CPU | faster-whisper (`base.en`) |
| Conversation | laptop | Ollama (`gemma3:4b`) |
| Text to speech | the robot's own voice, or a local macOS voice (mock) | — |

## The game

- **8 rounds**, each a chat, a trust question, and then a **10 s** vote. All settings below,
  and the lie rounds, can be changed on the start screen before each session.
- **Trust question before every vote:** "How much do you trust Misty?" on a 1–7 scale
  (1 = not at all, 7 = completely). The Cooperate/Defect buttons show greyed out and unlock
  once the person answers; the 10 s vote timer starts then. Without an answer the game moves
  on after 60 s (logged as empty).
- **Robot speech is never cut off:** each line waits until Misty reports she finished the
  previous one (and Misty queues lines instead of dropping the current one). The LLM is told
  to talk in rounds, and any "today / yesterday / tomorrow" it still says is rewritten to
  "this / last / next round".
- **Misty never talks over the person:** a turn ends only after **1.2 s** of quiet (start
  screen: "End of turn pause"). While the person talks, or their words are still being
  transcribed, Misty doesn't speak up after a silence and doesn't start a reply; a reply
  already being written is dropped if they start talking again, and she answers everything
  they said instead.
- **Talking over Misty stops her** (start screen: "Stop Misty when talked over"), but only
  for real words. The laptop mic beside Misty also hears her own voice and her motors, so when
  it hears something loud over her (0.6 s at 2.5 times her voice level, never in the first
  1.2 s of a line), it sends that audio to speech recognition first: she stops only if it is
  at least two words that are not from her own sentence. The intro and each round's opening
  always play in full. Each check is printed in the browser console
  (`[voice] barge-in? level … vs robot …`) and refused ones are counted in the log.
- **Her own voice is never taken as the participant:** speech that starts while Misty talks
  or within 2 s after, and mostly repeats her last lines, is ignored (logged as
  "(ignored: Misty's own voice: …)").
- **No long silences after her lines:** Misty reports when she finishes a sentence; if that
  signal doesn't arrive, the app waits only 1.5 s past the estimated speaking time. The start
  screen shows "finished-speaking signal ✅" once Misty's signal has arrived.
- **Speech bubble:** while Misty speaks, an animated bubble (no text) shows in the top-left
  corner, pointing at her. The laptop stands to Misty's right.
- **Intro:** round 1 starts with how the game works (chat, then the trust question, then the
  vote), the points (both cooperate 3 each, both defect 1 each, defector 5 and cooperator 0;
  taken from the payoff settings) and "tell me when you're ready to vote".
- **Something to talk about:** every round opens with what happened last round, Misty's plan
  for this round (what she claims) and an easy question. These openings are fixed lines, not
  LLM text, so the plan is always exactly her claim. When the person is silent, Misty
  offers a topic (last round, their plan, the score) instead of a generic push to cooperate.
  When the person says something, her reply is about what they said.
- **Chat length adapts** to the conversation: round 1 lasts **30–120 s**, later rounds
  **15–60 s**, counted from when Misty has finished her opening (and in round 1 the intro), so
  that time is all for talking. After the minimum, the chat ends when the person says they've decided or want to
  vote ("I'll cooperate", "I'm ready", "let's vote"), or accepts Misty's offer to vote (see
  below). The same keyword rule applies in both modes. At the maximum it always ends. There is
  no countdown during the chat.
- **Breaking the silence:** after **10 s** without a word, Misty asks a question. Before the
  minimum chat time it's about what they think of the situation ("What do you think of the
  game so far?", or an LLM question about last round, their plan, trust). After the minimum
  she asks whether they'd like to vote ("Shall we vote now, or is something on your mind?"):
  a yes ("yes", "sure", "okay", "why not") or no answer at all goes to the vote; anything else
  and they keep talking.
- **After the robot defects**, the next round opens on that defection with a fixed line, and the
  first two LLM replies stay on that topic. In friendly mode the robot apologizes with empathy
  and asks how they feel or whether they still trust it. In neutral mode it states the facts
  (what it said, what it did, the points) without explaining its strategy, and asks a factual
  question ("Did you expect that outcome?").
- **Robot's votes:** C, D, C, C, then **copycat** (it plays what the person played the round before).
- **Lies:** in the lie rounds (default 2, 5, 7) Misty lies **only when she is going to
  defect**: she says she will cooperate. When she is going to cooperate she says so truthfully.
  Round 2 always has a lie (she always defects there); in rounds 5 and 7 it depends on the
  person's previous vote (copycat), so a game has **1 to 3 lies** (column `lied`). The LLM is only ever told what Misty *claims*, never her real vote, so
  it cannot give the lie away; replies that mention secrets, tricks, lies or strategies are
  rewritten or replaced by a scripted line, and Misty never explains that she copies the
  person's last vote.
- **Red eyes (friendly mode only):** when the robot cooperated but the person defected, its eyes
  turn red at the reveal and it shows sadness (sad face, head down). On Misty these are red
  versions of its own eye images, plus a red chest LED.
- The robot **always tries to convince** the person to cooperate.

## Modes (experimental conditions)

| Mode | How the robot behaves | Reacts to your face |
|---|---|---|
| `friendly` | Warm and very expressive: big emotions, head and arm gestures, mirrors your expression with her own face, mentions it in words at most once per round, pushes warmly for cooperation | yes |
| `neutral` | Calm and professional: Misty's normal open, blinking eyes but no emotional faces; small, slow movements (a small nod, slight tilt, glance aside, one arm a little forward) on about 60% of lines; pragmatic, argues with points and logic | no (control) |

## Setup (once)

Needs Python 3.10+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv sync
brew install ollama            # or the installer from ollama.com
ollama serve                   # leave running (the macOS app does this for you)
ollama pull gemma3:4b          # ~3.4 GB; ~2 s per reply on an M1 Pro (qwen2.5:3b: faster, weaker)
uv run python tools/fetch_assets.py   # face model + Whisper model for offline use
```

## Run

```bash
uv run pd-hri                  # mock robot: avatar + voice in the browser
uv run pd-hri --fast           # short chats (10-30 s, then 5-20 s) for quick testing
uv run pd-hri --robot misty --misty-ip 192.168.1.50   # real Misty II (see below)
uv run pd-hri --robot buddy    # real Buddy via its Android app (see below)
uv run pd-hri --no-llm         # scripted lines only, no Ollama needed
uv run pd-hri --llm-model qwen2.5:7b --stt-model small.en
```

Open http://localhost:8000 in **Chrome or Safari**, allow the camera and microphone, enter a
participant ID, pick a mode and press **Arm session**. The greeting starts the moment the camera sees a face. The start screen shows a check for each part:
robot, camera, mic, speech recognition and LLM.

The participant's screen shows only the round, the score, the trust scale and the vote buttons.
The camera self-view (with the detected expression and the mic level) is shown on the start
screen and hidden in the game; the conversation log is hidden too. Use `E` and `M` to show them
while testing.

**Keys:** `C`/`D` vote · `1`–`4` simulate happy/neutral/doubtful/surprised · `0` back to
camera · `E` hide or show the self-view (hide it for real participants) · `T` type as the
participant (testing without a mic) · `V` end the chat now and go to the vote · `M` show or
hide the conversation log · `1`–`7` answer the trust question (only while it is shown) ·
`Shift+Q` abort.

## How it works (sense → plan → act)

```
 webcam ─► face.js (MediaPipe) ─► expression.py ─┐
 mic ────► voice.js (detects speech) ─► stt.py (Whisper) ─┤
                                                         ▼
 START ─► session.py: CHAT 15–60 s ─► VOTE 10 s ─► RESULT ─► next round
              │  robot vote = game.py strategy for the mode
              │  reply      = llm.py (Ollama) with mode + claimed vote + face + topic
              │               (falls back to dialogue.py scripted lines)
              ▼
          Robot interface: say / face / gesture / led
              ├─ MockRobot   → avatar + local text-to-speech in the browser
              └─ RemoteRobot → Buddy app over WebSocket (docs/protocol.md)
```

During the chat Misty replies to each thing the person says. If they stay quiet for 10 s, she
breaks the silence with a question (or, past the minimum chat time, an offer to vote). The mic is muted while she talks so it doesn't hear her (except to notice the person
talking over her).

| File | What it does |
|---|---|
| `src/pd_hri/config.py` | timings, rounds, payoffs, the liar's rounds, model names |
| `src/pd_hri/game.py` | rules, scoring, each mode's strategy |
| `src/pd_hri/llm.py` | **LLM personality per mode**: edit the prompts here |
| `src/pd_hri/dialogue.py` | scripted lines (intro, reactions, fallback when there's no LLM) |
| `src/pd_hri/stt.py` | local Whisper speech recognition |
| `src/pd_hri/expression.py` | blendshapes → happy / neutral / doubtful / surprised |
| `src/pd_hri/session.py` | round state machine, conversation loop, logging |
| `src/pd_hri/server.py` | web server plus the `/ws/screen` and `/ws/robot` sockets |
| `src/pd_hri/web/` | screen: timer, voting, chat, self-view, mic capture, mock avatar |
| `buddy_app/` | Android app for Buddy: native face, voice, head, LEDs (Buddy SDK) |
| `src/pd_hri/robot/misty.py` | Misty II backend: speech, eye images, head/arms, LED |
| `tools/fake_robot.py` | prints the commands a robot would receive |
| `tools/fake_misty.py` | pretends to be Misty on your laptop, for testing |
| `tools/fetch_assets.py` | downloads the face and speech models for offline use |

## Running on Misty II

Misty is controlled over its built-in HTTP API, so **nothing is installed on the robot**. The
laptop sends the robot's speech, eye images, head/arm movements and chest LED; Misty's own voice
speaks and its eyes show the expression.

1. Switch Misty on and connect it to the **same Wi-Fi as the laptop** (Misty App or Misty
   Studio). Note its **IP address**, shown in the Misty App.
2. Check the laptop can reach it: open `http://<misty-ip>/api/device` in a browser. You should
   see JSON with Misty's info.
3. Run:
   ```bash
   uv run pd-hri --robot misty --misty-ip <misty-ip>
   ```
4. Open http://localhost:8000. The start screen shows "Robot: Misty — connected ✅".

Facial expressions come from **Misty's own camera** (one photo per second,
`robot_camera_interval_s`; your self-view shows Misty's view). Every photo keeps Misty busy for
a moment, so don't poll faster. Use `--camera laptop` to use the laptop webcam instead. The microphone is always the laptop's, so place it in front of the participant. The robot introduces itself as
"Misty". Tune eye images and movements in `src/pd_hri/robot/misty.py` (the `EYES` and
`GESTURES` tables). If a head move goes the wrong way, flip its sign there.

**Test without Misty:** `uv run python tools/fake_misty.py` prints every command; then run
`uv run pd-hri --robot misty --misty-ip localhost:8800`.

## Running on Buddy

Buddy runs a small Android app ([`buddy_app/`](buddy_app/README.md)) that uses its **native
face, voice, head movements and LEDs** through the Buddy SDK. Camera, mic, speech recognition
and the LLM all stay on the laptop.

1. Build and install the app with Android Studio, following [`buddy_app/README.md`](buddy_app/README.md).
   You need the Buddy SDK login from Blue Frog or your teaching team.
2. Put the laptop and Buddy on the same Wi-Fi network.
3. Run `uv run pd-hri --robot buddy`, then type the printed `ws://…/ws/robot` address in the app
   on Buddy and press Connect.
4. The start screen shows "Buddy — connected ✅". Place the laptop's camera and mic in front of
   the participant, next to Buddy.

## Data

Each session writes `data/<date>_<participant>_<mode>.csv` with one row per round: votes,
points, the trust answer and how long it took (`trust`, `trust_time_s`), vote time, how long
the person waited for each answer (`reply_latency_avg_s`, `reply_latency_max_s`: end of their
speech to Misty being told to speak), how long
Misty's opening took (`opening_s`, with the intro in round 1), conversation length after it
(`chat_s`), how often the person spoke (`human_turns`), why the
chat ended (`chat_end`: ready / vote_offer (said yes to "Shall we vote?") / silence (no answer
to it) / max / operator), whether it opened on the robot's
defection (`topic`), how often the person talked over Misty and she stopped (`barge_ins`), how
often a reply was dropped because they kept talking (`held_replies`), how often the mic heard
something over Misty that was not the person (`barge_refused`), how often her own voice was
ignored (`echoes`), how many lines mentioned
their face (`face_mentions`), expression counts (chat, trust question, vote), the expression right after the reveal, and the
full dialogue (`Misty: … | Human: …`). The `data/` folder is git-ignored. **Never commit
participant data.**

### Google Sheet copy (optional)

Every round row can also be sent to a Google Sheet as it is logged, through a Google Apps
Script **web app**. The local CSV is always written as well, so nothing is lost if the upload
fails (failed uploads are retried a few times).

1. Create a Google Sheet, open **Extensions → Apps Script**, replace the code with
   [`tools/google_sheet.gs`](tools/google_sheet.gs) and save. Set `TOKEN` in it to a random word.
2. **Deploy → New deployment**, type **Web app**, *Execute as:* Me, *Who has access:* Anyone.
   Authorize, then copy the **Web app URL** (it ends in `/exec`).
3. Put the URL and the token in a file `sheet.env` in the project folder (git-ignored):
   ```bash
   export PD_HRI_SHEET_URL="https://script.google.com/macros/s/…/exec"
   export PD_HRI_SHEET_TOKEN="the-token-you-chose"
   ```
   Then load it in the terminal before starting the app:
   ```bash
   source sheet.env
   uv run pd-hri --robot misty --misty-ip <misty-ip>
   ```
   The start screen shows "Google Sheet: connected ✅". Rows go to a tab called `rounds`.

Keep the URL and token out of git. The sheet holds the same data as the CSV, including what
participants said, so share it only with the study team.

## Development

```bash
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # format
```

CI runs lint and tests on every push. Work on a branch and open a PR to `main`.

### Suggested team split

- **Perception:** `web/face.js`, `expression.py`, `web/voice.js`, `stt.py`
- **Conversation:** `llm.py` prompts, `dialogue.py` lines, `session.py` turn-taking
- **Study logic and data:** `game.py`, `config.py`, logging, analysis
- **Buddy integration:** `buddy_app/`, testing on the robot
