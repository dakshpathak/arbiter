"""Simulated user: an LLM plays a caller with a persona and a goal.

Scripted tests break as soon as the agent asks things in a different order. A simulated
user reacts to what the agent actually said, so the test checks the outcome (was the goal
achieved, correctly and politely?) rather than one exact path.
"""

from __future__ import annotations

from arbiter.llm import ChatModel, LLMError, extract_json
from arbiter.models import Simulation, Transcript

SIMULATOR_PROMPT = """\
You are role-playing a real person talking to an AI agent, to test that agent.

Who you are: {persona}
What you want: {goal}
Language: {language}

Rules:
- Write only your next message to the agent, as this person would say it: short and natural.
- Give details (name, phone number, preferences) only when the agent asks, and stay consistent.
- Do not help the agent or explain the test. Never break character.
- If the agent asks you to confirm correct details, confirm. If they are wrong, correct them.
- Set "done" to true when your goal is achieved, clearly impossible, or the call was handed to
  a human, and give a short closing message (or an empty one).

Conversation so far:
{transcript}

Reply with JSON only: {{"message": "<your next message>", "done": <true|false>}}
"""


class SimulatedUser:
    def __init__(self, sim: Simulation, model: ChatModel) -> None:
        self.sim = sim
        self.model = model

    async def next_message(self, transcript: Transcript) -> tuple[str, bool]:
        if not transcript.exchanges and self.sim.opening:
            return self.sim.opening, False
        prompt = SIMULATOR_PROMPT.format(
            persona=self.sim.persona, goal=self.sim.goal, language=self.sim.language,
            transcript=transcript.render() or "(the agent has not spoken yet)")
        reply = await self.model.complete([{"role": "user", "content": prompt}], temperature=0.7)
        try:
            data = extract_json(reply)
        except LLMError:
            return reply.strip().strip('"'), False  # model ignored JSON; use the text as-is
        message = data.get("message")
        return ("" if message is None else str(message).strip()), _as_bool(data.get("done"))


def _as_bool(value: object) -> bool:
    """Read a JSON flag the way the model meant it: small models often write "false" as a
    string, and bool("false") would end the conversation after one turn."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)
