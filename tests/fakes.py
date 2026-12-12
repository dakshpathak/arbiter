import json

from arbiter.models import AgentReply, ToolCall


class FakeJudge:
    """Returns queued replies; records prompts."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, messages, *, temperature=None):
        self.prompts.append(messages[-1]["content"])
        return self.replies.pop(0) if self.replies else json.dumps({"score": 5, "reason": "fine"})


class EchoAgent:
    """Tiny rule-based agent used through the python target."""

    greeting = "Hello, how can I help?"

    def __init__(self, fail_every: int = 0) -> None:
        self.calls = 0
        self.fail_every = fail_every

    async def reply(self, history):
        self.calls += 1
        text = history[-1]["content"].lower()
        if "order" in text:
            return AgentReply(text="Your order 1001 has shipped (Waiting for reply)" if "messy" in text
                              else "Your order 1001 has shipped and arrives in 2 days.",
                              tool_calls=[ToolCall(name="lookup_order", arguments={"order_id": "1001"},
                                                   result={"status": "shipped"})],
                              latency_ms=120.0)
        if "human" in text:
            return {"text": "Connecting you to a person.", "handoff": True, "latency_ms": 90.0}
        return "Sorry, could you repeat that?"


class FakeConversation:
    def __init__(self, replies, greeting="Hi"):
        self.replies = list(replies)
        self.greeting = greeting
        self.sent = []
        self.closed = False

    async def send(self, text):
        self.sent.append(text)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, AgentReply) else AgentReply(text=r)

    async def close(self):
        self.closed = True


class FakeTarget:
    name = "fake"

    def __init__(self, make_replies):
        self.make_replies = make_replies
        self.conversations = []

    async def open(self):
        conv = FakeConversation(self.make_replies(len(self.conversations)))
        self.conversations.append(conv)
        return conv

    async def aclose(self):
        pass
