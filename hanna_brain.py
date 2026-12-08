"""
hanna_brain.py - connects Hanna's brain (Qwen3 in Ollama) to her long-term memory

Every time you speak, Hanna:
  1. searches her memory for anything related to what you said
  2. sends your words + those memories + the last few lines of chat to Qwen3
  3. saves the exchange, so she remembers it next time

"Remember that ..." is saved as a permanent fact.

Needs (same folder): hanna_long_memory.py
Test by typing:   python hanna_brain.py
Use in Hanna:     from hanna_brain import HannaBrain
                  brain = HannaBrain()
                  reply = brain.ask(text_from_speech)
"""

import json
import re
import urllib.request
from collections import deque
from datetime import datetime

from hanna_long_memory import HannaLongMemory

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
BRAIN_MODEL = "qwen3:4b-instruct"
USER_NAME = "Alkesh"

PERSONALITY = (
    "You are Hanna, a formal, polite and precise personal assistant created by {user}. "
    "Your replies are spoken aloud, so keep them to one to three short sentences, "
    "with no lists, markdown or emojis. "
    "Use the memories provided when they are relevant; never invent facts about {user}. "
    "If you do not know something, say so plainly."
)


class HannaBrain:
    def __init__(self, memory=None, model=BRAIN_MODEL, history_turns=6, min_score=0.55, debug=False):
        self.memory = memory or HannaLongMemory()
        self.model = model
        self.min_score = min_score
        self.debug = debug   # True = print what memory is doing
        self.history = deque(maxlen=history_turns * 2)   # short-term: recent chat lines

    # ---------- main entry point ----------
    def ask(self, text):
        text = text.strip()
        if not text:
            return ""

        # 1a. explicit "remember ..." -> permanent fact, no need to ask Qwen3
        fact = self._extract_fact(text)
        if fact:
            self.memory.remember(fact, kind="fact")
            self._dbg(f"SAVED FACT -> {fact}")
            reply = "Understood. I will remember that."
            self._log(text, reply, save=False)
            return reply

        # 1b. a statement about yourself ("my birthday is on May 21st") -> save it too,
        #     then let Qwen3 reply normally
        fact = self._auto_fact(text)
        if fact:
            self.memory.remember(fact, kind="fact")
            self._dbg(f"SAVED FACT (automatic) -> {fact}")

        # 2. find related memories
        hits = self.memory.search(text, k=5, min_score=self.min_score)
        if hits:
            for h in hits:
                self._dbg(f"FOUND ({h['score']}) -> {h['text'][:80]}")
        else:
            self._dbg("FOUND nothing relevant")
        memory_block = "\n".join(f"- ({h['created'][:10]}) {h['text']}" for h in hits)

        # 3. build the prompt for Qwen3
        system = PERSONALITY.format(user=USER_NAME)
        system += f"\nCurrent date and time: {datetime.now():%A %d %B %Y, %H:%M}."
        if memory_block:
            system += f"\nThings you remember about {USER_NAME}:\n{memory_block}"
        messages = [{"role": "system", "content": system}, *self.history,
                    {"role": "user", "content": text}]

        # 4. ask the brain
        reply = self._chat(messages)

        # 5. remember this exchange
        self._log(text, reply, save=True)
        return reply

    # ---------- helpers ----------
    def _chat(self, messages):
        body = json.dumps({"model": self.model, "messages": messages, "stream": False,
                           "keep_alive": "30m",          # keep Qwen3 loaded so replies stay fast
                           "options": {"temperature": 0.4}}).encode("utf-8")
        req = urllib.request.Request(OLLAMA_CHAT_URL, data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                content = json.loads(r.read())["message"]["content"]
        except Exception:
            return "I am sorry, my brain is not responding. Please check that Ollama is running."
        # strip any <think>...</think> reasoning some Qwen models emit
        return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()

    def _log(self, user_text, reply, save):
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply})
        if save:
            try:
                self.memory.remember_conversation(user_text, reply)
                self._dbg(f"SAVED CONVERSATION (total memories: {self.memory.stats()['memories']})")
            except MemoryError:
                pass   # memory full - keep talking, just stop saving

    def _dbg(self, msg):
        if self.debug:
            print(f"   [memory] {msg}")

    @classmethod
    def _auto_fact(cls, text):
        """Detect personal statements like 'my birthday is on May 21st' or 'I work at Amazon'."""
        t = re.sub(r"^(?:hanna[,!]?\s*)", "", text.strip(), flags=re.IGNORECASE).rstrip(".!")
        if "?" in text or re.match(r"^(what|when|where|who|why|how|which|do|does|did|is|are|can|could|will|would|should)\b",
                                   t, re.IGNORECASE):
            return None
        if re.match(r"^(my\s+\w+.*\b(is|are|was|were)\b\s+\S+"
                    r"|i\s*(am|'m)\s+\S+"
                    r"|i\s+(live|work|study|like|love|hate|prefer|have|own|was born|support|play)\b\s+\S+)",
                    t, re.IGNORECASE):
            return cls._to_third_person(t)
        return None

    @staticmethod
    def _to_third_person(fact):
        fact = re.sub(r"\bmy\b", f"{USER_NAME}'s", fact, flags=re.IGNORECASE)
        fact = re.sub(r"\bI am\b|\bI'm\b", f"{USER_NAME} is", fact, flags=re.IGNORECASE)
        verbs = {"have": "has", "live": "lives", "work": "works", "study": "studies", "like": "likes",
                 "love": "loves", "hate": "hates", "prefer": "prefers", "own": "owns",
                 "support": "supports", "play": "plays"}
        fact = re.sub(r"\bI\s+(" + "|".join(verbs) + r")\b",
                      lambda m: f"{USER_NAME} {verbs[m.group(1).lower()]}", fact, flags=re.IGNORECASE)
        fact = re.sub(r"\bI\b", USER_NAME, fact)
        return fact[0].upper() + fact[1:]

    @staticmethod
    def _extract_fact(text):
        """'Hanna, remember that my exam is on Friday' -> 'Alkesh's exam is on Friday'"""
        m = re.match(r"^(?:hanna[,!]?\s*)?(?:please\s+)?remember(?:\s+that)?\s+(.+)$",
                     text.strip(), re.IGNORECASE)
        if not m:
            return None
        fact = m.group(1).strip().rstrip(".")
        fact = re.sub(r"\bmy\b", f"{USER_NAME}'s", fact, flags=re.IGNORECASE)
        fact = re.sub(r"\bI am\b|\bI'm\b", f"{USER_NAME} is", fact, flags=re.IGNORECASE)
        fact = re.sub(r"\bI\b", USER_NAME, fact)
        return fact


# Type to Hanna: python hanna_brain.py
if __name__ == "__main__":
    brain = HannaBrain(debug=True)
    print("Talk to Hanna (type 'quit' to stop). Try: remember that my exam is on Friday")
    print("Type 'memories' to list the last 10 things she has stored.\n")
    while True:
        try:
            said = input("You:   ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if said.lower() in {"quit", "exit", "bye"}:
            break
        if said.lower() == "memories":
            for m in brain.memory.recent(10):
                print(f"   #{m['id']} [{m['kind']}] {m['text'][:90]}")
            print("  ", brain.memory.stats(), "\n")
            continue
        print("Hanna:", brain.ask(said), "\n")
