"""(Mali engine app) :class:`ApprovalBroker`'s job on the tablet: ask the operator on the device.

``approval.py`` (unchanged) decides WHICH actions need approval (its RiskPolicy) and how a
refusal reads to the model; its broker asked in the PC console. Here the question goes to
the app's ActionApprovals (android-bridge's consent card over the app being operated, or a
heads-up notification while the overlay grant is missing) through ``device_client.js``
(``deviceAskApproval``). Same interface: ``request(review) -> Decision``, one question at a
time, an unanswered question refused after ``timeout_s`` (and withdrawn from the screen).
"""

import asyncio

import js

from .approval import Decision, Review


class OverlayApprovalBroker:
    def __init__(self, emit, timeout_s: float = 120.0) -> None:
        self._emit = emit  # the page's log line
        self._timeout = timeout_s
        self._lock = asyncio.Lock()

    @property
    def pending(self) -> bool:
        return self._lock.locked()

    async def request(self, review: Review) -> Decision:
        async with self._lock:
            self._emit(f"[approval needed] the agent wants to {review.summary} — {review.reason}")
            ask = js.deviceAskApproval(review.summary, review.reason)
            try:
                allow = bool(await asyncio.wait_for(ask, self._timeout))
            except asyncio.TimeoutError:
                js.deviceCancelApproval(ask.id)
                self._emit(f"[approval] no answer in {int(self._timeout)}s — refused")
                return Decision(False, f"the operator did not answer within {int(self._timeout)}s")
            self._emit("[approval] allowed once" if allow else "[approval] refused")
            return Decision(True) if allow else Decision(False, "the operator refused")

    def answer(self, line: str) -> bool:
        """The console broker's typed-answer route; on the tablet answers come from the prompt."""
        return False

    def cancel(self) -> None:
        """Nothing to refuse here: an open question is withdrawn by its timeout."""
