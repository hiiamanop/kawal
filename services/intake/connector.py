from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import uuid4

from contracts.models import (
    DeliveryStatus,
    OutboundMessageCommand,
    OutboundSendReceipt,
    RawMessage,
)


class IntakeConnector(Protocol):
    def normalize(self, payload: object) -> RawMessage: ...

    def receive(
        self,
        message: RawMessage,
        quoted_source_message_id: str | None = None,
        case_key: str | None = None,
    ) -> bool: ...

    def health_check(self) -> bool: ...


class MessageConnector(Protocol):
    def send_text(
        self,
        command: OutboundMessageCommand,
        connection: object = None,
    ) -> OutboundSendReceipt: ...


class OfflineReplayConnector:
    def message(
        self,
        *,
        tenant_id: str,
        conversation_id: str,
        source_message_id: str,
        text: str,
        received_at: datetime,
    ) -> RawMessage:
        return RawMessage(
            message_id=f"{tenant_id}:{source_message_id}",
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            source_message_id=source_message_id,
            text=text,
            received_at=received_at,
        )

    def health_check(self) -> bool:
        return True


class InMemoryMessageConnector:
    """Channel-neutral outbound connector for replay, drafts, and tests."""

    def __init__(self) -> None:
        self._sent_messages: list[dict[str, Any]] = []
        self._receipts: dict[str, OutboundSendReceipt] = {}

    @property
    def sent_messages(self) -> list[dict[str, Any]]:
        return list(self._sent_messages)

    def send_text(
        self,
        command: OutboundMessageCommand,
        connection: object = None,
    ) -> OutboundSendReceipt:
        del connection
        existing = self._receipts.get(command.idempotency_key)
        if existing is not None:
            return existing

        now = datetime.now(timezone.utc)
        source_message_id = f"draft_{uuid4().hex[:12]}"
        receipt = OutboundSendReceipt(
            send_id=source_message_id,
            idempotency_key=command.idempotency_key,
            source_message_id=source_message_id,
            status=DeliveryStatus.SENT,
            sent_at=now,
            payload_hash=command.payload_hash,
        )
        self._receipts[command.idempotency_key] = receipt
        self._sent_messages.append(
            {
                "id": source_message_id,
                "to": command.recipient_phone,
                "text": command.text,
                "quoted_msg_id": command.quoted_source_message_id,
                "timestamp": now.isoformat(),
                "idempotency_key": command.idempotency_key,
            }
        )
        return receipt
