"""Tier-2 owner approval: parking authority-bearing proposals at the owner's boundary.

A proposal touching the owner's own levers (gate scripts, deploy/rollback, unit
files, checkpoint and sudo machinery) is validated like any other, then parked in
``awaiting_owner`` with a durable question; silence past the TTL is a refusal.
The class owns the parking/reconcile logic; SelfImprovementManager keeps thin
delegating methods and the registry lock around transitions.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

from skynet.core.improvement_errors import SelfImprovementError
from skynet.core.sudo_gate import answer_is_approval
from skynet.core.time import parse_timestamp, utc_datetime_now, utc_now

log = logging.getLogger("skynet.core.owner_signoff")

OWNER_SIGNOFF_STATUS = "awaiting_owner"
OWNER_SIGNOFF_TTL_SECONDS = 7 * 24 * 3600.0


class OwnerSignoff:
    def __init__(self, manager: Any) -> None:
        self._manager = manager

    def state(
        self,
        proposal_id: str,
        record: dict[str, object],
        authority_paths: list[str],
        commit: str,
        health: dict[str, object],
    ) -> str:
        """Hold a Tier-2 proposal at the owner's boundary; return "" once his word is on file.

        The question is durable and keyed by the proposal (``promote:{proposal_id}``), so a
        crash between asking and parking cannot ask him twice, and the owner answers it in
        Telegram with the same ``/answer Разрешить`` the sudo gate uses. Silence is a
        refusal, exactly as there: an unanswered or refused question leaves the proposal
        parked, and ``reconcile_awaiting_owner`` is what resumes an approved one.
        """
        question_id = str(record.get("owner_question_id") or "")
        answer = self._manager.store.answer_for(question_id) if (self._manager.store is not None and question_id) else None
        text = str(answer.get("answer", "")) if answer else ""
        if answer is not None and answer_is_approval(text):
            self._manager._emit(
                "proposal_owner_approved",
                {"proposal_id": proposal_id, "paths": authority_paths, "question_id": question_id, "answer": text[:200]},
            )
            return ""
        if self._manager.store is None:
            # Parking without a channel would wait forever: nobody could ever
            # answer. Refuse instead, so the proposal stays retryable once an
            # owner channel exists.
            return "owner signoff is unavailable: no owner channel to ask through; the proposal is not parked"
        proposals = self._manager._read_proposals()
        entry = proposals.get(proposal_id)
        if entry is None:
            return f"validated proposal not found: {proposal_id}"
        entry["status"] = OWNER_SIGNOFF_STATUS
        entry["owner_signoff_paths"] = list(authority_paths)
        entry["owner_signoff_health"] = health
        entry.setdefault("owner_signoff_at", utc_now())
        if answer is not None:
            entry["failure_class"] = "owner_refused"
            entry["failure"] = f"the owner refused promotion: {text[:200]}"
            refusal = f"the owner refused promotion of this proposal: {text[:200]}"
        else:
            entry["failure_class"] = "owner_signoff_required"
            entry["failure"] = f"proposal touches the organism's own authority: {', '.join(authority_paths)}"
            refusal = (
                "proposal touches the organism's own authority and needs the owner's word before promotion: "
                + ", ".join(authority_paths)
                + "; it is parked, the question is in Telegram, and silence is a refusal"
            )
        if not question_id:
            question_id = str(self._manager.store.ask_question(
                self.question(record, authority_paths, commit, proposal_id),
                options=["Разрешить", "Запретить"],
                run_id=None,
                ttl_seconds=OWNER_SIGNOFF_TTL_SECONDS,
                question_key=f"promote:{proposal_id}",
            ))
            entry["owner_question_id"] = question_id
        if not question_id:
            entry["status"] = "rejected"
            entry["failure_class"] = "owner_signoff_unavailable"
            entry["failure"] = "the owner question could not be created; the proposal is not parked without one"
            self._manager._write_proposals(proposals)
            return "owner signoff is unavailable: the question could not be created; the proposal is not parked without one"
        self._manager._write_proposals(proposals)
        self._manager._emit(
            "proposal_awaiting_owner",
            {
                "proposal_id": proposal_id,
                "paths": authority_paths,
                "commit": commit,
                "question_id": question_id,
                "refused": answer is not None,
            },
        )
        return refusal

    @staticmethod
    def question(record: dict[str, object], authority_paths: list[str], commit: str, proposal_id: str) -> str:
        """The question the owner reads: which authority-bearing paths, and why.

        The hypothesis is stored on the record itself (``propose_files`` spreads ``metadata``
        into it), not under a nested ``metadata`` key -- measured on the first live probe,
        where reading the nested key left the owner staring at an empty "why".
        """
        hypothesis = record.get("hypothesis")
        problem = str(hypothesis.get("problem", "")).strip() if isinstance(hypothesis, dict) else ""
        expected = str(hypothesis.get("expected_behavior", "")).strip() if isinstance(hypothesis, dict) else ""
        listed = "\n".join(f"• {path}" for path in authority_paths)
        why = f"Зачем: {problem[:400]}" if problem else "Зачем: (предложение не записало причину)"
        if expected:
            why += f"\nОжидаемо: {expected[:300]}"
        return (
            "🔐 Структурная правка ждёт твоего слова\n\n"
            "Прогон предлагает изменить то, что определяет полномочия самого организма:\n"
            f"{listed}\n\n"
            f"Коммит {commit[:12]} · предложение {proposal_id}\n"
            f"{why}\n\n"
            "Тест-гейт она уже прошла. Без твоего «да» правка не встанет, и прогон не продолжится.\n"
            "Нажми кнопку «Разрешить» или «Запретить» в Telegram или WebUI (или ответь /answer)."
        )

    def reconcile(self) -> list[dict[str, object]]:
        """Resume or reject the proposals parked at the owner's boundary.

        A Tier-2 proposal waits for an answer that arrives long after the run that asked is
        gone, so the resume has to be somebody else's step. The supervisor calls this beside
        ``reconcile_awaiting_reboot``; the run that proposed never gets to decide.
        """
        proposals = self._manager._read_proposals()
        if not proposals:
            return []
        resolved: list[dict[str, object]] = []
        for proposal_id, record in proposals.items():
            if str(record.get("status", "")) != OWNER_SIGNOFF_STATUS:
                continue
            question_id = str(record.get("owner_question_id") or "")
            answer = self._manager.store.answer_for(question_id) if (self._manager.store is not None and question_id) else None
            text = str(answer.get("answer", "")) if answer else ""
            if answer is not None and not answer_is_approval(text):
                record["status"] = "rejected"
                record["failure_class"] = "owner_refused"
                record["failure"] = f"the owner refused promotion: {text[:200]}"
                proposals[proposal_id] = record
                self._manager._write_proposals(proposals)
                self._manager._cleanup_worktree(str(record.get("worktree", "")))
                resolved.append({"proposal_id": proposal_id, "status": "rejected", "reason": "owner refused"})
                continue
            if answer is None:
                # Silence is a refusal on the owner's clock: the question lives
                # OWNER_SIGNOFF_TTL_SECONDS, and an expired (or never answered)
                # one rejects the proposal instead of parking it forever and
                # wedging the worktree quota.
                stamp = record.get("owner_signoff_at") or record.get("created_at")
                expired = False
                if isinstance(stamp, str):
                    with contextlib.suppress(ValueError):
                        expired = (utc_datetime_now() - parse_timestamp(stamp)).total_seconds() >= OWNER_SIGNOFF_TTL_SECONDS
                else:
                    expired = True
                if expired:
                    record["status"] = "rejected"
                    record["failure_class"] = "owner_signoff_expired"
                    record["failure"] = "the owner did not answer within the signoff window; silence is a refusal"
                    proposals[proposal_id] = record
                    self._manager._write_proposals(proposals)
                    self._manager._cleanup_worktree(str(record.get("worktree", "")))
                    resolved.append({"proposal_id": proposal_id, "status": "rejected", "reason": "owner signoff expired"})
                continue
            health = record.get("owner_signoff_health")
            if not isinstance(health, dict) or not health.get("ok"):
                log.warning("cannot resume %s: no passing health recorded at its validation", proposal_id)
                continue
            record["status"] = "validated"
            self._manager._write_proposals(proposals)
            try:
                promoted = self._manager.promote_pending(proposal_id, health)
            except SelfImprovementError as exc:
                current = self._manager._read_proposals().get(proposal_id, record)
                resolved.append(
                    {"proposal_id": proposal_id, "status": str(current.get("status", "")), "reason": str(exc)[:200]}
                )
                continue
            resolved.append({"proposal_id": proposal_id, "status": "awaiting_reboot", "commit": promoted, "owner_approved": True})
        return resolved
