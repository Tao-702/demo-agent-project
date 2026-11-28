import re
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MAX_TIMEZONE_LENGTH = 128
_ZONE_NAME = re.compile(r"[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)*")


def get_current_time(timezone: str) -> str:
    if len(timezone) > MAX_TIMEZONE_LENGTH or not _ZONE_NAME.fullmatch(timezone):
        raise ValueError("请提供有效的 IANA 时区，例如 Asia/Shanghai。")
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("无法识别该 IANA 时区，例如 Asia/Shanghai。") from None
    return datetime.now(zone).isoformat(timespec="seconds")
