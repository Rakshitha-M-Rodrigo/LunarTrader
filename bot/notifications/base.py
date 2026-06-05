"""Base notifier interface — all notification channels implement this."""

from abc import ABC, abstractmethod


class BaseNotifier(ABC):
    """Send a plain-text or markdown message through a notification channel.

    Example:
        class MyNotifier(BaseNotifier):
            async def send(self, message: str) -> None:
                ...
    """

    @abstractmethod
    async def send(self, message: str) -> None:
        """Send `message` to the configured destination."""
