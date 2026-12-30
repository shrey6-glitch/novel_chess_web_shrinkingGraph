#!/usr/bin/env python3
"""
llm_player.py - let an LLM play Novel Chess through the game's existing REST API.

The LLM plays GOLD (the side a human normally plays). The built-in computer
opponent plays BLUE exactly as it does for human participants. The server is
NOT modified; this script just talks to it over HTTP the way index.html does.

Setup
-----
    pip install requests anthropic openai        # install only the SDK(s) you need
    export ANTHROPIC_API_KEY=...                 # and/or OPENAI_API_KEY=...

    # terminal 1 - start the game server (see README)
    PORT=5002 python3 server.py

    # terminal 2 - run the harness
    python3 llm_player.py --provider anthropic --model <model-id> --games 10
    python3 llm_player.py --provider openai    --model <model-id> --games 10
    python3 llm_player.py --provider random --games 2     # smoke test, no API key needed

    # Gemini (or anything else with an OpenAI-compatible endpoint):
    python3 llm_player.py --provider openai --model <gemini-model-id> \
        --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
        --api-key-env GEMINI_API_KEY

Experimental knobs (these are your independent variables)
---------------------------------------------------------
  --context move     every move is a brand-new, stateless prompt (no memory at all)
  --context game     the model remembers the conversation within a game, but not across games
  --context session  the model remembers everything across all games (can it learn?)

  --memory lessons   (with --context game) after each game the model rewrites ~5 notes for itself; those
                     notes, and only those, are shown at the start of the next game. Saved to notes.txt.
  --legal-moves / --no-legal-moves   list legal moves in the prompt, or make the model work them out
  --temperature, --model, --max-retries, --games, ...

Outputs
-------
  runs/<run_id>/log.jsonl    one line per model call (prompt, raw reply, parse, legality, tokens, latency)
  runs/<run_id>/games.csv    one line per game (outcome, #moves, #illegal attempts, ...)
  runs/<run_id>/config.json  the exact settings used
  game_logs/P-<run_id>/      the server's own CSVs, in the same format as human participants

NOTE: the server writes LLM games into game_logs/ next to the human data. The
participant folder is named LLM_..., so they are easy to tell apart, but you may
prefer to run the server from a separate copy of the project folder.
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone

import requests

SYSTEM_PROMPT = """You are playing a two-player strategy game on a graph (a network of nodes joined by edges).
You control the GOLD pieces. A computer opponent controls the BLUE pieces. You move first, then the
opponent, and so on. The goal is to capture ALL of the opponent's pieces.

Choose each move yourself by reasoning about the position. Do not write or run code; no tools are available.

On every turn, finish your reply with exactly one JSON object on its own line, in this form:
{"reason": "<one or two sentences explaining your choice>", "from": "<node id>", "to": "<node id>"}
where "from" is the node holding one of your pieces and "to" is the node it moves to."""


# ───────────────────────────── LLM back-ends ──────────────────────────────

class LLM:
    """chat(system, messages) -> (text, usage_dict).  messages = [{'role','content'}, ...]

    chat() adds two things every provider needs on a free/low tier:
      * pacing: wait at least `min_interval` seconds between calls (--min-interval)
      * retries: back off and retry when the API says "rate limited" / "overloaded"
    Subclasses implement _chat()."""

    min_interval = 0.0
    _last_call = 0.0

    def chat(self, system, messages, tries=6):
        for i in range(tries):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last_call = time.time()
                return self._chat(system, messages)
            except Exception as e:
                status = getattr(e, "status_code", None)
                text = str(e).lower()
                retryable = status in (429, 500, 502, 503, 504, 529) or "rate" in text or "quota" in text
                if not retryable or i == tries - 1:
                    raise
                pause = min(90, 5 * 2 ** i)
                print(f"  API busy/rate-limited (status {status}); retrying in {pause}s "
                      f"[{i + 1}/{tries - 1}]", file=sys.stderr)
                time.sleep(pause)

    def _chat(self, system, messages):
        raise NotImplementedError


class AnthropicLLM(LLM):
    def __init__(self, model, temperature, max_tokens, api_key_env, **_):
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.environ[api_key_env or "ANTHROPIC_API_KEY"])
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def _chat(self, system, messages):
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages)
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        r = self.client.messages.create(**kw)
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, {"in": r.usage.input_tokens, "out": r.usage.output_tokens}


class OpenAILLM(LLM):
    def __init__(self, model, temperature, max_tokens, api_key_env, base_url, **_):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ[api_key_env or "OPENAI_API_KEY"], base_url=base_url,
                             timeout=600)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.custom_endpoint = bool(base_url)

    def _chat(self, system, messages):
        kw = dict(model=self.model,
                  messages=[{"role": "system", "content": system}] + messages)
        if self.custom_endpoint:      # Ollama/Gemini etc.: cap reply length so a rambling model can't stall a move
            kw["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        r = self.client.chat.completions.create(**kw)
        u = r.usage
        return r.choices[0].message.content or "", {
            "in": getattr(u, "prompt_tokens", None), "out": getattr(u, "completion_tokens", None)}


def make_llm(args):
    kw = dict(model=args.model, temperature=args.temperature, max_tokens=args.max_tokens,
              api_key_env=args.api_key_env, base_url=args.base_url)
    llm = None
    if args.provider == "anthropic":
        llm = AnthropicLLM(**kw)
    elif args.provider == "openai":
        llm = OpenAILLM(**kw)
    if llm is not None:
        llm.min_interval = args.min_interval
    return llm  # None for the 'random' provider: handled in the game loop, no model call


# ───────────────────────────── game server client ─────────────────────────

class Server:
    def __init__(self, base_url, participant_id):
        self.base = base_url.rstrip("/")
        self.http = requests.Session()           # keeps the Flask session cookie
        # /api/history?prolific_id=... is how the real app names the participant folder
        r = self.http.get(f"{self.base}/api/history", params={"prolific_id": participant_id})
        r.raise_for_status()
        self.participant_id = r.json()["participant_id"]
        try:        # does this game version delete edges as the game goes on?
            self.shrinking = bool(self.http.get(f"{self.base}/api/config").json().get("shrink_graph", False))
        except Exception:
            self.shrinking = False

    def new_game(self):
        r = self.http.post(f"{self.base}/api/new_game", json={})
        r.raise_for_status()
        return r.json()

    def legal_moves(self, game_id, node):
        r = self.http.get(f"{self.base}/api/legal_moves",
                          params={"game_id": game_id, "key": node, "player": "white"})
        r.raise_for_status()
        return sorted(r.json()["moves"], key=int)

    def move(self, game_id, frm, to):
        r = self.http.post(f"{self.base}/api/move",
                           json={"game_id": game_id, "from_key": frm, "to_key": to})
        return r.status_code, r.json()

    def strategy(self, text):
        self.http.post(f"{self.base}/api/strategy", json={"strategy": text})


# ───────────────────────────── prompt building ────────────────────────────

SHAPES = ["Circle", "Diamond", "Triangle", "Square"]   # matches TYPE_NAMES in server.py


def describe_pieces(board, color):
    items = sorted(((int(n), SHAPES[c[1]]) for n, c in board.items() if c and c[0] == color))
    return ", ".join(f"{shape} at node {n}" for n, shape in items) or "(none)"


def legal_table(board, legal):
    lines = []
    for node in sorted(legal, key=int):
        if legal[node]:
            shape = SHAPES[board[node][1]]
            dests = []
            for d in legal[node]:
                tag = " (captures)" if board.get(d) else ""
                dests.append(f"{d}{tag}")
            lines.append(f"  {shape} at node {node} can move to: {', '.join(dests)}")
    return "\n".join(lines)


def graph_text(graph):
    return "\n".join(f"  {n}: {' '.join(graph['adj'][n])}"
                     for n in sorted(graph["adj"], key=int))


def edge_list(edges):
    return ", ".join(f"{min(a, b, key=int)}-{max(a, b, key=int)}" for a, b in edges)


SHRINK_RULE = ("SHRINKING GRAPH: after every move (yours and the opponent's), one connection (edge) between "
               "two nodes permanently disappears. The graph never becomes completely disconnected, but the "
               "available paths shrink over time. The graph below is the graph at the START of the game; "
               "each turn you are told which edges have since been removed.")


def position_text(board, legal, show_legal, last_opp, removed=None, new_removed=None):
    s = [f"Your pieces (gold): {describe_pieces(board, 'white')}",
         f"Opponent pieces (blue): {describe_pieces(board, 'black')}"]
    if new_removed:
        s.append(f"Edges that just disappeared: {edge_list(new_removed)}.")
    if removed:
        s.append(f"All edges removed so far (these connections no longer exist): {edge_list(removed)}.")
    if last_opp:
        cap = " and captured one of your pieces" if last_opp.get("captured") else ""
        shape = SHAPES[board[last_opp['to_key']][1]] if last_opp["to_key"] in board else "piece"
        s.append(f"Opponent's last move: {shape} from node {last_opp['from_key']} "
                 f"to node {last_opp['to_key']}{cap}.")
    if show_legal:
        s.append("Legal moves for you:\n" + legal_table(board, legal))
    return "\n".join(s)


def full_prompt(game, board, legal, show_legal, last_opp, header="", shrinking=False,
                removed=None, new_removed=None):
    return (f"{header}GAME RULES\n" + "\n".join(game["rules_lines"]) + "\n"
            + (SHRINK_RULE + "\n" if shrinking else "") + "\n"
            "Pieces move along the edges of this graph. Each line is  node: neighbouring nodes\n"
            + graph_text(game["params"]["graph"]) + "\n\n"
            "CURRENT POSITION\n" + position_text(board, legal, show_legal, last_opp, removed, new_removed)
            + "\n\n" 'Your move. End your reply with the JSON object.')


def update_prompt(board, legal, show_legal, last_opp, removed=None, new_removed=None):
    return ("CURRENT POSITION\n" + position_text(board, legal, show_legal, last_opp, removed, new_removed)
            + "\n\n" 'Your move. End your reply with the JSON object.')


# ───────────────────────────── reply parsing ──────────────────────────────

def parse_move(text):
    """Return (from, to, reason) as strings, or (None, None, reason_or_None)."""
    for m in reversed(re.findall(r"\{[^{}]*\}", text, flags=re.S)):
        try:
            d = json.loads(m)
        except json.JSONDecodeError:
            continue
        if "from" in d and "to" in d:
            return str(d["from"]).strip(), str(d["to"]).strip(), str(d.get("reason", ""))
    m = re.search(r"from\D{0,15}(\d+)\D{1,25}to\D{0,15}(\d+)", text, flags=re.I | re.S)
    if m:
        return m.group(1), m.group(2), None
    return None, None, None


# ───────────────────────────── main game loop ─────────────────────────────

def get_legal(server, game_id, board):
    return {n: server.legal_moves(game_id, n)
            for n, c in board.items() if c and c[0] == "white"}


REFLECT_SYSTEM = ("You are a careful player reviewing a game you just played of a two-player strategy "
                  "game on a graph. You control the GOLD pieces against a computer opponent (BLUE). "
                  "Your goal is to get better over repeated games by keeping short notes for yourself.")


def move_record(board, chosen, res, n):
    """One factual line describing a turn (used to build the post-game review)."""
    frm, to = chosen
    shape = SHAPES[board[frm][1]]
    line = f"Move {n}: you moved your {shape} from node {frm} to node {to}"
    line += " and captured a blue piece" if board.get(to) else " (no capture)"
    cm = res.get("computer_move")
    if cm:
        cshape = SHAPES[res["board"][cm["to_key"]][1]] if cm["to_key"] in res["board"] else "piece"
        line += f"; blue replied {cshape} from node {cm['from_key']} to node {cm['to_key']}"
        if cm.get("captured"):
            line += " capturing one of your pieces"
            if cm["to_key"] == to:
                line += " (the piece you had just moved)"
    line += f". Pieces now: gold {res['white_count']}, blue {res['black_count']}."
    if res.get("removed_edges"):
        line += f" Edges that then disappeared: {edge_list(res['removed_edges'])}."
    return line


def reflect(llm, args, game, game_no, outcome, record, notes, logf):
    """Ask the model to rewrite its notes after a game. Returns the new notes text."""
    result = {"gold_wins": "You WON.", "blue_wins": "You LOST (all your pieces were captured)."}.get(
        outcome, f"The game ended ({outcome}).")
    prompt = (f"GAME {game_no} IS OVER. {result}\n\nRULES OF THE GAME\n" + "\n".join(game["rules_lines"])
              + "\n\nWHAT HAPPENED, MOVE BY MOVE\n" + "\n".join(record)
              + "\n\nYOUR CURRENT NOTES\n" + (notes or "(none yet)")
              + "\n\nUpdate your notes for future games. Write at most 5 short bullet points: practical "
                "lessons about how to play well against this opponent (patterns worth repeating, mistakes "
                "to avoid). Keep them general, without relying on specific node numbers, and drop old "
                "notes that turned out unhelpful. Reply with the bullet list only.")
    try:
        text, usage = llm.chat(REFLECT_SYSTEM, [{"role": "user", "content": prompt}])
    except Exception as e:                       # keep the old notes rather than crash a long run
        print(f"  (reflection failed, keeping old notes: {e})", file=sys.stderr)
        return notes
    text = text.strip()[:args.notes_max_chars]
    logf.write(json.dumps(dict(notes_after_game=game_no, notes=text, reflect_prompt=prompt,
                               tokens=usage)) + "\n")
    logf.flush()
    return text or notes


def play_game(server, llm, args, game_no, session_msgs, logf, notes="", record=None, game_out=None):
    """Play one game. Returns a summary dict. session_msgs is the running conversation
    (only used for --context session; passed in so it persists across games).
    notes: lessons from earlier games (--memory lessons), shown at the start of the game.
    record / game_out: filled in so main() can run the post-game reflection."""
    game = server.new_game()
    if game_out is not None:
        game_out.update(game)
    gid, board = game["game_id"], game["board"]
    n_moves = n_illegal = n_fallback = 0
    last_opp, outcome = None, "unfinished"
    game_msgs = []          # conversation within this game (--context game)
    first_turn = True
    shrinking = server.shrinking
    removed_all, new_removed = [], []      # edges deleted so far / in the latest round (shrinking graph only)

    while n_moves < args.max_moves:
        legal = get_legal(server, gid, board)
        all_moves = [(f, t) for f, ts in legal.items() for t in ts]
        if not all_moves:
            outcome = "gold_no_moves"
            break

        # ---- choose which prompt this turn gets, and which history goes with it
        if args.context == "move":
            user = full_prompt(game, board, legal, args.legal_moves, last_opp, shrinking=shrinking,
                               removed=removed_all, new_removed=new_removed)
            history = []
        else:
            history = session_msgs if args.context == "session" else game_msgs
            if first_turn:
                hdr = f"GAME {game_no} of {args.games}.\n\n" if args.context == "session" else ""
                if notes:
                    hdr += ("NOTES FROM YOUR PREVIOUS GAMES (written by you after each game; "
                            "use them if they help):\n" + notes + "\n\n")
                user = full_prompt(game, board, legal, args.legal_moves, last_opp, header=hdr,
                                   shrinking=shrinking, removed=removed_all, new_removed=new_removed)
            else:
                user = update_prompt(board, legal, args.legal_moves, last_opp,
                                     removed=removed_all, new_removed=new_removed)
        first_turn = False

        turn_msgs = history + [{"role": "user", "content": user}]
        chosen = None

        for attempt in range(args.max_retries + 1):
            t0 = time.time()
            if llm is not None:
                print(f"  game {game_no} move {n_moves + 1} (try {attempt + 1}): waiting for model...",
                      flush=True)
            if llm is None:                                   # --provider random
                f, t = random.choice(all_moves)
                text, usage = f'{{"reason": "random", "from": "{f}", "to": "{t}"}}', {}
            else:
                text, usage = llm.chat(SYSTEM_PROMPT, turn_msgs)
            dt = time.time() - t0
            frm, to, reason = parse_move(text)
            is_legal = frm in legal and to in legal.get(frm, [])
            if llm is not None:
                print(f"    -> {frm} to {to}  legal={bool(is_legal)}  ({dt:.0f}s)", flush=True)
            logf.write(json.dumps(dict(
                ts=datetime.now(timezone.utc).isoformat(), phase=getattr(args, 'phase', ''), game=game_no, game_id=gid,
                move=n_moves + 1, attempt=attempt, context=args.context,
                user_prompt=user if attempt == 0 else turn_msgs[-1]["content"],
                raw_reply=text, parsed_from=frm, parsed_to=to, reason=reason,
                legal=bool(is_legal), latency_s=round(dt, 2), tokens=usage,
                gold_left=sum(1 for c in board.values() if c[0] == "white"),
                blue_left=sum(1 for c in board.values() if c[0] == "black"),
            )) + "\n")
            logf.flush()
            turn_msgs.append({"role": "assistant", "content": text})
            if is_legal:
                chosen = (frm, to)
                break
            n_illegal += 1
            why = ("I couldn't find a valid JSON move in your reply." if frm is None else
                   f"Moving from node {frm} to node {to} is not a legal move.")
            turn_msgs.append({"role": "user", "content":
                              why + " Please choose a legal move and end with the JSON object."})

        if chosen is None:        # model never produced a legal move: record and fall back
            n_fallback += 1
            chosen = random.choice(all_moves)
            logf.write(json.dumps(dict(game=game_no, game_id=gid, move=n_moves + 1,
                                       fallback_random_move=list(chosen))) + "\n")
            turn_msgs.append({"role": "assistant", "content":
                              f'(The system played a random legal move for you: from {chosen[0]} to {chosen[1]}.)'})

        # keep the exchange in memory for the context modes
        if args.context == "session":
            history[:] = turn_msgs
        elif args.context == "game":
            # store only the prompt and the reply that was actually played (not the failed retries), and keep
            # the first exchange (rules + graph + notes) plus the last N exchanges, so a long game cannot
            # overflow the model's context window (Ollama's default is 4096 tokens)
            history.append({"role": "user", "content": user})
            history.append(turn_msgs[-1])
            if args.history_turns > 0 and len(history) > 2 * (args.history_turns + 1):
                history[:] = history[:2] + history[-2 * args.history_turns:]

        code, res = server.move(gid, *chosen)
        if code != 200:
            print(f"  server rejected move {chosen}: {res}", file=sys.stderr)
            outcome = "server_error"
            break
        n_moves += 1
        if record is not None:
            record.append(move_record(board, chosen, res, n_moves))
        board, last_opp = res["board"], res.get("computer_move")
        new_removed = [tuple(e) for e in res.get("removed_edges", [])]
        removed_all += new_removed
        if res["game_over"]:
            outcome = {"white": "gold_wins", "black": "blue_wins"}.get(res["winner"], "over")
            break
    else:
        outcome = "max_moves_reached"

    # tell the model how it went (matters for --context game / session)
    if args.context != "move":
        history = session_msgs if args.context == "session" else game_msgs
        result = {"gold_wins": "You won!", "blue_wins": "You lost - all your pieces were captured."}.get(
            outcome, f"The game ended ({outcome}).")
        history.append({"role": "user", "content": f"GAME OVER. {result}"})
        history.append({"role": "assistant", "content": "Understood."})

    w = sum(1 for c in board.values() if c[0] == "white")
    b = sum(1 for c in board.values() if c[0] == "black")
    return dict(game=game_no, game_id=gid, outcome=outcome, moves=n_moves,
                illegal_attempts=n_illegal, fallback_moves=n_fallback,
                gold_left=w, blue_left=b, margin=w - b)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:5002", help="game server address")
    p.add_argument("--provider", choices=["anthropic", "openai", "random"], default="random")
    p.add_argument("--model", help="model id (required unless --provider random)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (e.g. for Gemini)")
    p.add_argument("--api-key-env", default=None, help="env var holding the API key")
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--context", choices=["move", "game", "session"], default="game")
    p.add_argument("--memory", choices=["none", "lessons"], default="none",
                   help="'lessons': after each game the model rewrites a short list of notes, which are shown "
                        "at the start of the next game (needs --context game)")
    p.add_argument("--history-turns", type=int, default=6,
                   help="with --context game: how many of the most recent turns the model sees, besides the "
                        "first prompt (rules/graph/notes). Keeps long games inside the context window. "
                        "0 = keep everything")
    p.add_argument("--test-games", type=int, default=0,
                   help="FREEZE MODE (train -> freeze -> test). After the training games, freeze the latest notes "
                        "and play this many fresh test games with them (no reflection/learning). 0 = off")
    p.add_argument("--train-until-margin", type=int, default=None,
                   help="freeze mode: stop training once the summed margin over the last --window games is at "
                        "least this (e.g. 6). Omit to always train for --max-train-games")
    p.add_argument("--window", type=int, default=5, help="freeze mode: rolling window (games) for the criterion")
    p.add_argument("--max-train-games", type=int, default=20,
                   help="freeze mode: training cap. 0 = no training (a control: test with --notes-file or no notes)")
    p.add_argument("--notes-file", default=None,
                   help="freeze mode: start from the notes in this file (e.g. another run's frozen_notes.txt)")
    p.add_argument("--notes-max-chars", type=int, default=1500, help="cap on the length of the notes")
    p.add_argument("--legal-moves", action=argparse.BooleanOptionalAction, default=True,
                   help="include the list of legal moves in each prompt")
    p.add_argument("--temperature", type=float, default=None, help="omit to use the model default")
    p.add_argument("--max-tokens", type=int, default=2000)
    p.add_argument("--max-retries", type=int, default=3, help="re-asks after an illegal/unparseable move")
    p.add_argument("--max-moves", type=int, default=150, help="safety cap on moves per game")
    p.add_argument("--min-interval", type=float, default=0.0,
                   help="minimum seconds between API calls (use e.g. 6-12 on free tiers with request-per-minute limits)")
    p.add_argument("--ask-strategy", action=argparse.BooleanOptionalAction, default=True,
                   help="after the last game, ask the 'what strategies did you use?' question")
    p.add_argument("--label", default="", help="short tag added to the run id")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="runs")
    args = p.parse_args()

    if args.provider != "random" and not args.model:
        p.error("--model is required for this provider")
    if args.memory == "lessons" and (args.context != "game" or args.provider == "random"):
        p.error("--memory lessons needs --context game and a real model (not --provider random)")
    if args.test_games > 0:
        if args.context != "game":
            p.error("freeze mode (--test-games) needs --context game")
        if args.max_train_games > 0 and (args.memory != "lessons" or args.provider == "random"):
            p.error("training in freeze mode needs --memory lessons and a real model")
        args.games = args.max_train_games + args.test_games
    if args.seed is not None:
        random.seed(args.seed)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = re.sub(r"[^A-Za-z0-9_-]", "", args.label or (args.model or "random"))[:30]
    run_id = f"LLM_{tag}_{stamp}"
    outdir = os.path.join(args.out, run_id)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(dict(vars(args), run_id=run_id, system_prompt=SYSTEM_PROMPT), f, indent=2)

    llm = make_llm(args)
    server = Server(args.url, run_id)
    print(f"run {run_id}  | provider={args.provider} model={args.model} context={args.context} "
          f"memory={args.memory} legal_moves={args.legal_moves}\nlogs: {outdir}/")

    session_msgs, summaries, notes = [], [], ""
    freeze = args.test_games > 0
    if args.notes_file:
        notes = open(args.notes_file, encoding="utf-8").read().strip()
        print(f"starting notes loaded from {args.notes_file} ({len(notes)} chars)")
    result = {}
    with open(os.path.join(outdir, "log.jsonl"), "a", encoding="utf-8") as logf, \
         open(os.path.join(outdir, "games.csv"), "w", newline="", encoding="utf-8") as gf:
        writer = None

        def run_one(g, phase, learn):
            """Play game number g of a phase; if learn, rewrite the notes afterwards."""
            nonlocal writer, notes
            args.phase = phase
            record, game_info = [], {}
            s = play_game(server, llm, args, g, session_msgs, logf, notes=notes, record=record,
                          game_out=game_info)
            s["phase"] = phase
            s["notes_len"] = len(notes)                  # size of the notes the game was played with
            summaries.append(s)
            if learn and args.memory == "lessons" and record:
                notes = reflect(llm, args, game_info, g, s["outcome"], record, notes, logf)
                with open(os.path.join(outdir, "notes.txt"), "a", encoding="utf-8") as nf:
                    nf.write(f"=== after game {g} ({s['outcome']}) ===\n{notes}\n\n")
                print("  notes after this game:\n" + "\n".join("    " + ln for ln in notes.splitlines()))
            if writer is None:
                writer = csv.DictWriter(gf, fieldnames=list(s.keys()))
                writer.writeheader()
            writer.writerow(s); gf.flush()
            print(f"  [{phase}] game {g:>2}: {s['outcome']:<10} moves={s['moves']:<3} "
                  f"illegal={s['illegal_attempts']} fallback={s['fallback_moves']} "
                  f"pieces gold/blue={s['gold_left']}/{s['blue_left']} margin={s['margin']:+d}")
            return s

        if not freeze:
            for g in range(1, args.games + 1):
                run_one(g, "train", learn=True)
        else:
            # ---- phase 1: train until the rolling-margin criterion is met (or the cap is reached)
            met, games_to_criterion = False, None
            for g in range(1, args.max_train_games + 1):
                run_one(g, "train", learn=True)
                tr = [x["margin"] for x in summaries if x["phase"] == "train"]
                if args.train_until_margin is not None and len(tr) >= args.window \
                        and sum(tr[-args.window:]) >= args.train_until_margin:
                    met, games_to_criterion = True, g
                    print(f"  >>> CRITERION MET after {g} games: margin over the last {args.window} games = "
                          f"{sum(tr[-args.window:]):+d} (>= {args.train_until_margin}). Freezing the notes.")
                    break
            tr = [x["margin"] for x in summaries if x["phase"] == "train"]
            win = tr[-args.window:] if tr else []
            with open(os.path.join(outdir, "frozen_notes.txt"), "w", encoding="utf-8") as nf:
                nf.write(notes + "\n")
            if not met and args.max_train_games > 0:
                print(f"  >>> criterion NOT met in {args.max_train_games} games; freezing the latest notes anyway.")
            # ---- phase 2: fresh start with only the frozen notes, no further learning
            print(f"\n=== TEST PHASE: {args.test_games} games with frozen notes ({len(notes)} chars) ===")
            for g in range(1, args.test_games + 1):
                run_one(g, "test", learn=False)
            te = [x for x in summaries if x["phase"] == "test"]
            result = dict(run_id=run_id, criterion_met=met, games_to_criterion=games_to_criterion,
                          train_games=len(tr), train_window=args.window,
                          train_final_window_margin=sum(win) if win else None,
                          train_mean_margin=round(sum(tr) / len(tr), 3) if tr else None,
                          train_wins=sum(x["outcome"] == "gold_wins" for x in summaries if x["phase"] == "train"),
                          test_wins=sum(x["outcome"] == "gold_wins" for x in te),
                          test_games=len(te),
                          test_mean_margin=round(sum(x["margin"] for x in te) / len(te), 3),
                          notes_file=args.notes_file, frozen_notes=notes)
            with open(os.path.join(outdir, "run_result.json"), "w", encoding="utf-8") as rf:
                json.dump(result, rf, indent=2)
            print(f"\nRESULT: criterion_met={met}  train final-window margin={result['train_final_window_margin']}"
                  f"  ->  test wins {result['test_wins']}/{len(te)}, test mean margin {result['test_mean_margin']:+.2f}")

        if args.memory == "lessons" and notes:
            server.strategy(notes)          # final notes stand in for the "what strategies did you use?" answer
        if args.ask_strategy and llm is not None and args.context != "move" and not freeze:
            history = session_msgs if args.context == "session" else None
            if history is not None:     # in 'game' mode memory was per game, so there is nothing to recall
                q = "What strategies did you use to try to win? Answer in a few sentences."
                text, _ = llm.chat(SYSTEM_PROMPT, history + [{"role": "user", "content": q}])
                logf.write(json.dumps(dict(strategy_question=q, strategy_answer=text)) + "\n")
                server.strategy(text)
                print("\nStrategy answer:\n" + text)

    wins = sum(s["outcome"] == "gold_wins" for s in summaries)
    print(f"\nDone: {wins}/{len(summaries)} wins. Summary: {outdir}/games.csv")


if __name__ == "__main__":
    main()
