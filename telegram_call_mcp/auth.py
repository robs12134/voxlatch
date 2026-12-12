from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError

from .config import Settings


def _state_file(settings: Settings) -> Path:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings.data_dir / ".auth_state.json"


async def _notify_daemon_reload(settings: Settings) -> None:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(f"{settings.daemon_url}/reload-session")
            if resp.status_code == 200:
                print("Daemon reloaded session:", resp.json())
    except Exception:
        pass


async def _send_code(settings: Settings, phone: str) -> None:
    client = TelegramClient(
        str(settings.session_path),
        settings.telegram_api_id,
        settings.telegram_api_hash,
    )
    await client.connect()
    try:
        if await client.is_user_authorized():
            me = await client.get_me()
            print(f"Already authorized as @{me.username or me.first_name} (id={me.id}, phone={me.phone})")
            return
        sent = await client.send_code_request(phone)
        sf = _state_file(settings)
        sf.write_text(
            json.dumps(
                {
                    "phone": phone,
                    "phone_code_hash": sent.phone_code_hash,
                }
            ),
            encoding="utf-8",
        )
        sf.chmod(0o600)
        print(f"OTP_SENT phone={phone} type={type(sent.type).__name__}")
    finally:
        await client.disconnect()


async def _verify_code(
    settings: Settings, code: str, password: str | None = None, phone: str | None = None
) -> None:
    sf = _state_file(settings)
    if not sf.exists():
        print("ERROR: No pending login found. Run --send-code first.", file=sys.stderr)
        sys.exit(1)
    saved = json.loads(sf.read_text(encoding="utf-8"))
    use_phone = phone or saved["phone"]
    phone_code_hash = saved["phone_code_hash"]

    client = TelegramClient(
        str(settings.session_path),
        settings.telegram_api_id,
        settings.telegram_api_hash,
    )
    await client.connect()
    try:
        try:
            await client.sign_in(
                phone=use_phone,
                code=code.strip().replace("-", "").replace(" ", ""),
                phone_code_hash=phone_code_hash,
            )
        except SessionPasswordNeededError:
            if not password:
                print("NEED_2FA_PASSWORD: This account has Two-Step Verification enabled. Re-run with --password.")
                sys.exit(2)
            await client.sign_in(password=password)

        me = await client.get_me()
        sf.unlink(missing_ok=True)
        print(f"AUTH_SUCCESS id={me.id} username=@{me.username or ''} name={me.first_name} phone={me.phone}")
    finally:
        await client.disconnect()

    await _notify_daemon_reload(settings)


async def _interactive(settings: Settings, phone: str) -> None:
    client = TelegramClient(
        str(settings.session_path),
        settings.telegram_api_id,
        settings.telegram_api_hash,
    )
    await client.start(
        phone=lambda: phone
        or input("Caller Telegram phone (with country code, e.g. +15551234567): ")
    )
    me = await client.get_me()
    print(f"Authenticated as @{me.username or me.first_name} (id={me.id}, phone={me.phone})")
    await client.disconnect()
    await _notify_daemon_reload(settings)


async def _check_status(settings: Settings) -> None:
    client = TelegramClient(
        str(settings.session_path),
        settings.telegram_api_id,
        settings.telegram_api_hash,
    )
    await client.connect()
    try:
        if await client.is_user_authorized():
            me = await client.get_me()
            print(f"AUTHORIZED id={me.id} username=@{me.username or ''} name={me.first_name} phone={me.phone}")
        else:
            print("NOT_AUTHORIZED")
    finally:
        await client.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Authenticate the Telegram caller account.")
    parser.add_argument(
        "--phone",
        default="",
        help="Phone number in international format, e.g. +15551234567",
    )
    parser.add_argument("--send-code", action="store_true", help="Request login OTP code")
    parser.add_argument("--verify-code", default="", help="Complete login with received OTP code")
    parser.add_argument("--password", default="", help="Optional 2FA password if enabled")
    parser.add_argument("--status", action="store_true", help="Check current authorization status")
    args = parser.parse_args()

    settings = Settings.load()
    if not settings.telegram_api_id or not settings.telegram_api_hash:
        print("ERROR: TELEGRAM_API_ID and TELEGRAM_API_HASH must be set in .env", file=sys.stderr)
        sys.exit(1)

    phone = args.phone or settings.telegram_phone
    if args.status:
        asyncio.run(_check_status(settings))
    elif args.send_code:
        if not phone:
            print("ERROR: Provide --phone or set TELEGRAM_PHONE in .env", file=sys.stderr)
            sys.exit(1)
        asyncio.run(_send_code(settings, phone))
    elif args.verify_code:
        asyncio.run(_verify_code(settings, args.verify_code, args.password or None, phone or None))
    else:
        asyncio.run(_interactive(settings, phone))


if __name__ == "__main__":
    main()
