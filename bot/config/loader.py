from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # IBKR
    ibkr_host: str = "127.0.0.1"
    ibkr_port: int = 4002           # 4002 = IB Gateway paper; 4001 = live; 7497 = TWS paper
    ibkr_client_id: int = 1

    # App
    log_level: str = "INFO"
    environment: str = "paper"      # "paper" | "live"

    # Risk — sensible defaults; override in .env for real trading
    max_risk_per_trade_pct: float = Field(default=0.01, ge=0.001, le=0.05)
    daily_loss_limit_pct: float = Field(default=0.03, ge=0.01, le=0.10)
    max_open_positions: int = Field(default=2, ge=1, le=10)
    max_contracts_per_symbol: int = Field(default=5, ge=1, le=50)
    # Opt-in: take 1 contract when sizing gives 0 and its risk <= this (0 = off).
    min_one_max_risk_pct: float = Field(default=0.0, ge=0.0, le=0.08)

    # Notifications (optional — both channels work independently)
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook_url: str = ""
    discord_username: str = "LunarTrader"


def load_config() -> Config:
    return Config()
