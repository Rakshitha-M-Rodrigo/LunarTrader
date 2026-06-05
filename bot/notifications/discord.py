"""Discord notifier — sends messages via a Discord webhook.

Requires:
    DISCORD_WEBHOOK_URL in .env

Setup (one-time):
    1. In your Discord server → channel settings → Integrations → Webhooks
    2. Create a new webhook, copy the URL.
    3. Add DISCORD_WEBHOOK_URL=<url> to .env.

Supports Discord markdown (bold **text**, inline code `text`, code blocks ```text```).
Messages over 2000 characters are automatically split.

Example:
    notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/...")
    await notifier.send("**Trade filled** LONG 3x MNG @ 3.500")
"""

import logging

import aiohttp

from bot.notifications.base import BaseNotifier

log = logging.getLogger(__name__)

_DISCORD_MAX_LENGTH = 1900  # conservative limit (Discord hard limit = 2000)


class DiscordNotifier(BaseNotifier):
    """Send messages to a Discord channel via webhook.

    Args:
        webhook_url: Full Discord webhook URL.
        username: Display name for the webhook bot (default: "LunarTrader").

    Example:
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/123/abc")
        await notifier.send("**Session summary**\\n...")
    """

    def __init__(self, webhook_url: str, username: str = "LunarTrader") -> None:
        self._url = webhook_url
        self._username = username

    async def send(self, message: str) -> None:
        if not self._url:
            log.debug("Discord webhook not configured — skipping notification")
            return
        # Split long messages so we never exceed Discord's limit
        chunks = self._split(message)
        async with aiohttp.ClientSession() as session:
            for chunk in chunks:
                await self._post(session, chunk)

    async def _post(self, session: aiohttp.ClientSession, content: str) -> None:
        payload = {"content": content, "username": self._username}
        try:
            async with session.post(
                self._url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                # 204 No Content is the normal success response from Discord webhooks
                if resp.status not in (200, 204):
                    body = await resp.text()
                    log.warning("Discord webhook returned %d: %s", resp.status, body)
                else:
                    log.debug("Discord notification sent")
        except Exception as exc:
            log.warning("Discord send failed (non-fatal): %s", exc)

    @staticmethod
    def _split(message: str) -> list[str]:
        if len(message) <= _DISCORD_MAX_LENGTH:
            return [message]
        chunks = []
        while message:
            chunks.append(message[:_DISCORD_MAX_LENGTH])
            message = message[_DISCORD_MAX_LENGTH:]
        return chunks
