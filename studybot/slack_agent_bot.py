"""[13주차 · 미니 프로젝트] ★★ 슬랙 봇 — 3교시 19장 «오늘 것을 붙이는 세 자리» 가 실제로 도는 봇

   10주차 slack_bot_mode/slack_rag_bot.py 에서 출발했습니다. 입구 · 출구(슬랙)는 그대로, 두뇌만 바뀌었습니다.

       10주차   rag_backend.ask()                    → 언제나 검색 · 한 번 묻고 끝
       13주차   bot_graph.Brain  (LangGraph 그래프)   → 분류 → ② Agentic RAG / ③ MCP 도구 + 승인
                                                       ① 같은 스레드는 이어서 기억

   전체 흐름

     슬랙 @봇 질문 ══ WebSocket (xapp) ══▶ 내 PC  slack_agent_bot.py
                                                  │  ① thread_id = f"{channel}-{thread_ts}"
                                                  ▼
                                          bot_graph.Brain.ask()      ← 그래프 + 체크포인터 + MCP 서버
                                                  │
                         ┌────────────────────────┴───────────────────────┐
                    끝까지 감                                          ⏸ interrupt (쓰기·삭제 도구)
                         │                                                │
     슬랙 스레드 ◀── 답 + 📚 근거 + 경로                    «승인이 필요합니다» 를 스레드에 올리고 함수 끝
                                                                          │   (봇은 아무도 기다리지 않는다)
                                                     몇 분 뒤 같은 스레드에 «@봇 승인» / «@봇 거부»
                                                                          ▼
                                                          Brain.resume() = Command(resume=…) → 이어서 실행

   슬랙에서 쓰는 법
     @봇 몇 주를 결석하면 제적되나요?        → ② 학칙에서 찾아 답 + 📚 근거
     (같은 스레드에서) @봇 그럼 휴학은요?     → ① 앞 질문을 기억해서 «휴학» 질문으로 풀어 답
     @봇 메모 남겨줘: 금요일 휴학 상담        → ③ ⏸ 승인 요청 → 같은 스레드에 @봇 승인 / @봇 거부
     @봇 내 메모 보여줘                       → ③ 읽기 도구라 승인 없이 바로
     @봇 검색 질문                            → (10주차 그대로) 어떤 조항이 뽑혔는지만
     @봇 도움말                               → 사용법

  ⚠️ 같은 슬랙 앱(xapp)으로 10주차 봇을 동시에 켜 두면 이벤트가 둘 중 한쪽으로 갈린다 — 하나만 켠다.
  ⚠️ 승인은 «요청한 사람» 또는 .env 의 SLACK_ALLOWED_USERS 만 할 수 있다 (남이 대신 누르는 것 방지).
  ⚠️ 체크포인터가 InMemorySaver 라서 봇을 껐다 켜면 스레드 기억 · 승인 대기가 모두 사라진다 (2교시 8장).

전제 (README.md «실행 순서»):
    python bot_graph.py 로 터미널에서 먼저 답이 나와야 한다 — 봇이 이상하면 범인을 가르는 기준점 ★

실행 (이 폴더에서):
    python slack_agent_bot.py            # 끝낼 때는 Ctrl+C
    python slack_agent_bot.py --no-mcp   # MCP 없이 (RAG 만 하는 팀)
"""

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")  # ★ 맨 위 — LANGSMITH_* 를 먼저 읽힌다

import os  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402

from slack_bolt import App  # noqa: E402
from slack_bolt.adapter.socket_mode import SocketModeHandler  # noqa: E402
from slack_sdk.errors import SlackApiError  # noqa: E402

# ★ 10주차와 다른 곳 — 두뇌가 그래프(Brain)로 바뀌었다
import bot_config as C  # noqa: E402  ✏️ 내 데이터 봇 설정 — 이 파일은 고치지 않아도 된다
from bot_graph import DANGEROUS, EMBED_MODEL, INDEX_DIR, MODEL, ROUTES, TOOL_MODEL, Brain, source_of  # noqa: E402
from bot_graph import search_raw as search  # noqa: E402  ← «검색» 모드 — 10주차와 같은 일, 인덱스는 bot_config.INDEX
from visual_diagram import render_diagram  # noqa: E402

SEARCH_WORDS = ("검색", "search")
HELP_WORDS = ("도움말", "help", "사용법")
APPROVE_WORDS = ("승인", "approve", "yes", "ㅇㅇ")
REJECT_WORDS = ("거부", "reject", "no", "취소")
MAX_QUESTION = 300  # 9주차 2교시 «입력 검증»
TRANSFORMER_IMAGE = {
    "type": "image",
    "image_url": "https://upload.wikimedia.org/wikipedia/commons/d/d5/The-Transformer-model-architecture_%282017%2C_color%29.png",
    "alt_text": "원래 Transformer의 인코더와 디코더. 왼쪽 인코더 출력이 오른쪽 디코더의 크로스 어텐션 층에 연결된다.",
}
TRANSFORMER_IMAGE_CREDIT = (
    "<https://commons.wikimedia.org/wiki/File:The-Transformer-model-architecture_(2017,_color).png"
    "|그림: Vaswani 외, Attention Is All You Need, 그림 1> · "
    "<https://creativecommons.org/licenses/by-sa/3.0/|CC BY-SA 3.0>\n"
    "왼쪽은 원문을 읽는 인코더, 오른쪽은 다음 토큰을 예측하는 디코더예요. "
    "가운데 연결선을 따라가면 인코더 출력이 디코더의 크로스 어텐션으로 전달돼요."
)

BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
APP_TOKEN = os.environ.get("SLACK_APP_TOKEN", "")
QUESTION_CHANNEL = os.environ.get("SLACK_CHANNEL", "").strip()
ALLOWED = {u.strip() for u in os.environ.get("SLACK_ALLOWED_USERS", "").split(",") if u.strip()}

if not BOT_TOKEN.startswith("xoxb-"):
    raise SystemExit("SLACK_BOT_TOKEN 은 xoxb- 로 시작해야 합니다.")
if not APP_TOKEN.startswith("xapp-"):
    raise SystemExit("SLACK_APP_TOKEN 은 xapp- 로 시작해야 합니다.")

app = App(token=BOT_TOKEN)
brain: Brain | None = None  # __main__ 에서 start()

USAGE = (
    f"{C.BOT_INTRO}입니다 🙂\n"
    + (f"• `임베딩이 뭐냐`처럼 질문하면 {C.DOC_NAME}를 찾아 근거와 함께 답합니다\n" if C.USE_RAG else "")
    + "• 질문 채널이나 DM에 바로 보내거나, 채널에서 `@봇 질문`으로 물어보세요.\n"
    + "• 같은 스레드에서 이어 물으면 앞 대화를 기억합니다 (`@봇 그럼 그건요?`)\n"
    + ("• `@봇 임베딩의 학습 위치만 찾아줘` — 관련 과목 검색\n"
       if C.USE_MCP else "")
    + ("• `@봇 검색 질문` — 어떤 문서가 뽑혔는지만" if C.USE_RAG else "")
)


# ── 1. 메시지 → 글자 ─────────────────────────────────────────────
def clean(text: str) -> str:
    return re.sub(r"<@[A-Z0-9]+>\s*", "", text or "").strip()  # 앞의 <@U07ABCDEF> 를 떼어 낸다


def to_mrkdwn(answer: str) -> str:
    """Slack에서 표와 그림의 줄바꿈을 유지한다."""
    parts = re.split(r"(```[^\n]*\n.*?```)", answer.strip(), flags=re.S)
    for index in range(1, len(parts), 2):
        parts[index] = re.sub(r"^```[^\n]*\n", "```\n", parts[index])
    for index in range(0, len(parts), 2):
        prose = parts[index].replace("**", "*")
        parts[index] = re.sub(r"(?m)(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$))+",
                              lambda match: "```\n" + match[0].strip() + "\n```\n", prose)
    return "".join(parts)


def search_text(question: str) -> str:
    lines = [f"🔎 *검색 결과* — 거리(작을수록 가깝다) · `{EMBED_MODEL}`"]
    for i, (doc, dist) in enumerate(search(question), 1):
        preview = doc.page_content[:80].replace("\n", " ")
        lines.append(f"{i}. `{dist:.3f}` *{source_of(doc)}*\n> {preview}…")
    return "\n".join(lines)


def approval_text(req: dict) -> str:
    calls = "\n".join(f"• `{c['name']}({c['args']})`" for c in req.get("calls", []))
    who = f"<@{req['requested_by']}>" if req.get("requested_by") else "요청한 사람"
    return (f"⏸ *승인이 필요합니다* — 되돌릴 수 없는 도구입니다\n{calls}\n"
            f"이 스레드에 `@봇 승인` 또는 `@봇 거부` 로 답해 주세요. ({who} 또는 허용된 사람만)")


def result_text(r: dict) -> str:
    if r["status"] == "waiting":
        return approval_text(r["approval"])
    sources = "\n".join(f"[{i}] {source}" for i, source in enumerate(r.get("sources", []), 1))
    tail = f"\n\n📚 *근거*\n{sources}" if sources else ""
    return f"{to_mrkdwn(r['answer'])}{tail}"


def update_reply(client, channel: str, ts: str, text: str, *, thread: str | None = None) -> None:
    diagram = re.search(
        r"(?m)^\*(번역할 때 두 부분이 연결되는 흐름|Q·K·V가 처리되는 흐름|구조와 처리 흐름)\*\s*\n"
        r"```\n(.*?)\n```", text, flags=re.S,
    )
    image_at = None
    if thread and diagram:
        transformer = diagram[1] == "번역할 때 두 부분이 연결되는 흐름"
        title = "Transformer 인코더·디코더 층 구조" if transformer else diagram[1]
        try:
            content = render_diagram(diagram[2], transformer=transformer)
            client.files_upload_v2(
                channel=channel, thread_ts=thread, file=content,
                filename="studybot-diagram.png", title=title, alt_txt=title,
            )
        except (OSError, ValueError, SlackApiError) as error:
            print(f"  그림 업로드 실패 — {error.response.get('error') if isinstance(error, SlackApiError) else error}")
            if transformer:
                image_at = diagram.group(0)
        else:
            text = text[:diagram.start()] + text[diagram.end():]
    blocks = []
    prose = []
    has_table = False
    image_pattern = re.escape(image_at) + "|" if image_at else ""
    for part in re.split(r"(" + image_pattern + r"```\n.*?```)", text, flags=re.S):
        if image_at and part == image_at:
            before = "".join(prose).strip()
            if before:
                blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": before}})
            blocks.append(TRANSFORMER_IMAGE)
            prose = [TRANSFORMER_IMAGE_CREDIT + "\n\n"]
            continue
        lines = part[4:-3].strip().splitlines() if part.startswith("```\n") else []
        rows = [line.strip()[1:-1].split("|") for line in lines if re.fullmatch(r"\s*\|.*\|\s*", line)]
        valid_table = (
            not has_table and 3 <= len(rows) == len(lines) <= 101
            and 2 <= len(rows[0]) <= 20
            and all(len(row) == len(rows[0]) for row in rows)
            and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in rows[1])
        )
        if not valid_table:
            prose.append(part)
            continue
        before = "".join(prose).strip()
        if before:
            blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": before}})
        prose.clear()
        blocks.append({
            "type": "table",
            "column_settings": [{"is_wrapped": True} for _ in rows[0]],
            "rows": [
                [{"type": "raw_text", "text": cell.strip() or "—"} for cell in row]
                for row in [rows[0], *rows[2:]]
            ],
        })
        has_table = True
    after = "".join(prose).strip()
    if after:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": after}})
    if (has_table or image_at) and all(len(block.get("text", {}).get("text", "")) <= 3000 for block in blocks):
        try:
            client.chat_update(channel=channel, ts=ts, text=text, blocks=blocks)
            return
        except SlackApiError as error:
            if error.response.get("error") not in {"invalid_blocks", "invalid_blocks_format"}:
                raise
    client.chat_update(channel=channel, ts=ts, text=text)


# ── 2. 답하기 — 자리부터 잡고, 답이 오면 고친다 (9 · 10주차 그대로) ──────
def answer(event: dict, client) -> None:
    channel = event["channel"]
    thread = event.get("thread_ts") or event["ts"]
    user = event.get("user", "")
    text = clean(event.get("text", ""))
    thread_id = f"{channel}-{thread}"  # ① ★ 스레드마다 기억 — 슬랙 스레드 하나 = LangGraph thread 하나
    meta = {"slack_user": user, "slack_channel": channel}
    print(f"받음 ← user={user} thread={thread_id} {text!r}")

    def post(msg: str):
        return client.chat_postMessage(channel=channel, thread_ts=thread, text=msg)

    if not text or text.lower() in HELP_WORDS:
        post(USAGE)
        return
    if len(text) > MAX_QUESTION:
        post(f"✋ 질문은 {MAX_QUESTION}자 이내로 부탁드립니다. (지금 {len(text)}자)")
        return

    first, _, rest = text.partition(" ")
    if first.lower() in SEARCH_WORDS and C.USE_RAG:  # 10주차 «검색» 모드 — LLM 없이 즉시
        try:
            post(search_text(rest.strip() or C.TOPIC))
        except Exception as e:
            post(f"⚠️ 검색 실패 — `{type(e).__name__}: {str(e)[:200]}`")
        return

    # ── ⏸ 이 스레드에 승인 대기 중인 요청이 있으면 — 이번 메시지는 «답» 이다 ──
    req = brain.pending(thread_id)
    if req is not None:
        word = text.split()[0].lower()
        if word not in APPROVE_WORDS + REJECT_WORDS:
            post("⏸ 이 스레드에 승인 대기 중인 요청이 있습니다. `@봇 승인` 또는 `@봇 거부` 로 먼저 답해 주세요.\n"
                 + approval_text(req))
            return
        if user != req.get("requested_by") and user not in ALLOWED:  # 남이 대신 승인하지 못하게
            post(f"🔒 승인은 <@{req.get('requested_by')}> 님 또는 허용된 사람만 할 수 있습니다.")
            return
        decision = "approve" if word in APPROVE_WORDS else "reject"
        holder = post(f"⏳ {'승인' if decision == 'approve' else '거부'} — 이어서 실행합니다…")
        try:
            r = brain.resume(thread_id, decision, meta)  # ★ Command(resume=…) — 같은 thread_id 로 재개
            msg = result_text(r)
            print(f"  재개 → {decision} · {' → '.join(r['path'])}")
        except Exception as e:
            msg = f"⚠️ 재개 실패 — `{type(e).__name__}: {str(e)[:200]}`"
            print(f"  실패 → {type(e).__name__}: {e}")
        update_reply(client, channel, holder["ts"], msg, thread=thread)
        return

    # ── 새 질문 — ① 자리 잡기 → ② 그래프 실행 → ③ 자리를 답(또는 승인 요청)으로 ★ ──
    holder = post(f"⏳ 생각 중… ({MODEL})")
    try:
        r = brain.ask(thread_id, text, user=user, meta=meta)
        msg = result_text(r)
        print(f"  {r['status']} → {' → '.join(r['path'])} · {r['sec']:.1f}초 · 스레드 메시지 {r['n_messages']}개")
    except Exception as e:
        msg = f"⚠️ 실패 — `{type(e).__name__}: {str(e)[:200]}`"
        print(f"  실패 → {type(e).__name__}: {e}")
    update_reply(client, channel, holder["ts"], msg, thread=thread)


# ── 3. 이벤트 연결 (9 · 10주차 그대로) ─────────────────────────────
@app.event("app_mention")
def on_mention(event, client):
    answer(event, client)


@app.event("message")
def on_message(event, client, context):
    text = event.get("text") or ""
    if event.get("subtype") or event.get("bot_id") or not event.get("user") or not text.strip():
        return
    if event.get("channel_type") == "im":
        answer(event, client)
        return
    if event["channel"] != QUESTION_CHANNEL:
        return
    # 채널의 봇 멘션은 app_mention 핸들러에서 처리한다.
    if f"<@{context.get('bot_user_id')}>" not in text:
        answer(event, client)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 60)
    print(f"봇         : {C.BOT_INTRO}  (갈래 {' · '.join(ROUTES)})")
    print(f"인덱스     : {INDEX_DIR}")
    print(f"모델       : {MODEL} (판단 · 답)  /  도구 모델 {TOOL_MODEL}")
    if C.USE_RAG:
        try:
            top = search(C.TOPIC, k=1)[0][0]  # 켜기 전에 인덱스를 한 번 읽어 본다 (10주차와 같은 점검)
            print(f"인덱스 확인 ✅ ({source_of(top)})")
        except SystemExit:
            raise
        except Exception as e:
            raise SystemExit(f"인덱스 검색 실패 — {type(e).__name__}: {e}\n"
                             "  → ollama 가 켜져 있나?  EMBED_MODEL 이 인덱스를 만든 모델과 같은가?")

    brain = Brain(use_mcp=C.USE_MCP and "--no-mcp" not in sys.argv).start()
    print(f"MCP 도구   : {', '.join(brain.tool_names) or '(끔)'}  · 승인 필요: {', '.join(sorted(DANGEROUS))}")
    print(f"승인 허용  : 요청한 사람{' + ' + ', '.join(sorted(ALLOWED)) if ALLOWED else ''}")
    print("슬랙 질문 채널이나 DM에서 바로 질문하거나 채널에서 @내앱이름 질문. 끝낼 때는 Ctrl+C")
    print("=" * 60)
    try:
        SocketModeHandler(app, APP_TOKEN).start()
    except SlackApiError as e:
        raise SystemExit(f"앱 토큰으로 연결하지 못했습니다: {e.response['error']}  → 9주차 실습 1 socket_hello.py 부터 다시")
    finally:
        brain.close()
