"""Telegram notifier — sends messages via the Telegram Bot API.

Requires:
    TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env

Setup (one-time):
    1. Message @BotFather on Telegram → /newbot → copy the token
    2. Message your bot once, then visit:
       https://api.telegram.org/bot<TOKEN>/getUpdates
       and copy the chat_id from the response.
    3. Add both values to .env.

Example:
    notifier = TelegramNotifier(bot_token="...", chat_id="...")
    await notifier.send("Trade filled: LONG 3x MNG @ 3.500")
"""

import logging

import aiohttp

from bot.notifications.base import BaseNotifier

log = logging.getLogger(__name__)

_API_URL = "https://api.telegram.org/bot{token}/sendMessage"


class TelegramNotifier(BaseNotifier):
    """Send messages to a Telegram chat via Bot API.

    Args:
        bot_token: Telegram bot token from @BotFather.
        chat_id: Numeric chat ID or @channel_username.
        parse_mode: "Markdown" (default) or "HTML".

    Example:
        notifier = TelegramNotifier(bot_token="123:ABC", chat_id="-100123456")
        await notifier.send("*Trade filled* 🟢 LONG 3x MNG @ 3.500")
    """

    def __init__(self, bot_token: str, chat_id: str, parse_mode: str = "Markdown") -> None:
        self._token = bot_token
        self._chat_id = chat_id
        self._parse_mode = parse_mode

    async def send(self, message: str) -> None:
        if not self._token or not self._chat_id:
            log.debug("Telegram not configured — skipping notification")
            return
        url = _API_URL.format(token=self._token)
        payload = {
            "chat_id": self._chat_id,
            "text": message,
            "parse_mode": self._parse_mode,
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        log.warning("Telegram API returned %d: %s", resp.status, body)
                    else:
                        log.debug("Telegram notification sent")
        except Exception as exc:
            log.warning("Telegram send failed (non-fatal): %s", exc)
