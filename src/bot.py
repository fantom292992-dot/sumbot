"""Telegram bot handlers, scheduling, Knowledge Base Q&A, and digest delivery."""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime
from zoneinfo import ZoneInfo

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatType, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import BotCommand, Message
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from src.config import Config
from src.formatting import sanitize_telegram_html, split_telegram_message, strip_html_tags
from src.storage import Storage
from src.summarizer import GeminiSummarizer

logger = logging.getLogger(__name__)


def extract_post_text(message: Message) -> str:
    """Extract text/caption from a Telegram message and preserve hidden text_link URLs."""
    base_text = (message.text or message.caption or "").strip()
    entities = message.entities or message.caption_entities or []

    extra_urls: list[str] = []
    for entity in entities:
        if entity.type == "text_link" and entity.url:
            if entity.url not in base_text and entity.url not in extra_urls:
                extra_urls.append(entity.url)

    if not extra_urls:
        return base_text

    links_block = "\n".join(extra_urls)
    if not base_text:
        return links_block
    return f"{base_text}\n\nПосилання з тексту:\n{links_block}"


def build_channel_message_link(
    chat_id: int,
    message_id: int,
    username: str | None,
) -> str | None:
    """Build a direct Telegram URL to a channel post."""
    if username:
        return f"https://t.me/{username}/{message_id}"
    chat_str = str(chat_id)
    if chat_str.startswith("-100"):
        return f"https://t.me/c/{chat_str[4:]}/{message_id}"
    return None


async def _send_chunk_safe(bot: Bot, chat_id: int, chunk: str) -> None:
    """Send an HTML chunk to Telegram, falling back to plain text if HTML parsing fails."""
    try:
        await bot.send_message(
            chat_id=chat_id,
            text=chunk,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )
    except TelegramBadRequest as exc:
        logger.warning("Telegram rejected HTML chunk (%s); falling back to plain text.", exc)
        plain = strip_html_tags(chunk)
        if plain:
            await bot.send_message(
                chat_id=chat_id,
                text=plain,
                disable_web_page_preview=True,
            )


async def _embed_post_best_effort(
    storage: Storage,
    summarizer: GeminiSummarizer,
    chat_id: int,
    message_id: int,
    text: str,
) -> bool:
    """Compute and store embedding for a post without interrupting ingestion on failure."""
    try:
        vector = await summarizer.embed_text(text)
        storage.save_post_embedding(chat_id, message_id, vector)
        return True
    except Exception as exc:
        logger.warning(
            "Could not embed post chat_id=%s msg_id=%s: %s",
            chat_id,
            message_id,
            exc,
        )
        return False


async def _backfill_embeddings(
    storage: Storage,
    summarizer: GeminiSummarizer,
    chat_id: int | None,
    limit: int = 5,
) -> int:
    """Lazily compute embeddings for recent posts that do not have them yet."""
    missing = storage.get_unembedded_posts(chat_id=chat_id, limit=limit)
    indexed = 0
    for post in missing:
        ok = await _embed_post_best_effort(
            storage,
            summarizer,
            post.chat_id,
            post.message_id,
            post.text,
        )
        if ok:
            indexed += 1
    return indexed


async def execute_summary(
    bot: Bot,
    config: Config,
    storage: Storage,
    summarizer: GeminiSummarizer,
    trigger_type: str,
    summary_lock: asyncio.Lock,
) -> None:
    """Collect unsummarized posts, generate digest via Gemini, send to DM, and move cutoff."""
    async with summary_lock:
        posts = storage.get_unsummarized_posts(config.source_channel_id)
        if not posts:
            if trigger_type == "manual" or config.notify_when_empty:
                await bot.send_message(
                    chat_id=config.owner_user_id,
                    text="📭 Нових повідомлень після попереднього дайджесту поки немає.",
                )
            return

        if trigger_type == "manual":
            if len(posts) > config.summary_batch_size:
                total_batches = math.ceil(len(posts) / config.summary_batch_size)
                status_text = (
                    f"⏳ Аналізую {len(posts)} нових повідомлень у 2 етапи "
                    f"({total_batches} пачок по {config.summary_batch_size} постів — "
                    "для максимальної точності)..."
                )
            else:
                status_text = f"⏳ Аналізую {len(posts)} нових повідомлень через Gemini..."
            await bot.send_message(chat_id=config.owner_user_id, text=status_text)

        try:
            raw_digest = await summarizer.summarize(posts)
            formatted_digest = sanitize_telegram_html(raw_digest)
            chunks = split_telegram_message(formatted_digest)
            if not chunks:
                raise RuntimeError("Formatted digest is empty")

            for chunk in chunks:
                await _send_chunk_safe(bot, config.owner_user_id, chunk)

            storage.record_summary_and_mark_posts(
                post_ids=[post.id for post in posts],
                content=formatted_digest,
                trigger_type=trigger_type,
                first_message_id=posts[0].message_id,
                last_message_id=posts[-1].message_id,
            )
            logger.info(
                "Delivered %s digest covering %d posts (msg %d..%d).",
                trigger_type,
                len(posts),
                posts[0].message_id,
                posts[-1].message_id,
            )
        except Exception as exc:
            logger.exception("Failed to create/deliver %s digest: %s", trigger_type, exc)
            try:
                await bot.send_message(
                    chat_id=config.owner_user_id,
                    text=(
                        "⚠️ Не вдалося сформувати або доставити дайджест "
                        f"({type(exc).__name__}). Повідомлення збережено в черзі — "
                        "контекст не втрачено, спробуй /sum трохи пізніше."
                    ),
                )
            except Exception:
                logger.exception("Failed to send error notification to owner.")


async def execute_question(
    bot: Bot,
    config: Config,
    storage: Storage,
    summarizer: GeminiSummarizer,
    question: str,
) -> None:
    """Search the cached Knowledge Base and answer the user's question via Gemini."""
    await bot.send_message(
        chat_id=config.owner_user_id,
        text="🔎 Шукаю релевантні пости в базі знань і готую відповідь...",
    )

    try:
        # Lazily index a small batch of unembedded posts if any exist.
        await _backfill_embeddings(storage, summarizer, config.source_channel_id, limit=3)

        query_embedding: list[float] | None = None
        try:
            query_embedding = await summarizer.embed_text(question)
        except Exception as exc:
            logger.warning("Query embedding failed (%s); falling back to keyword search.", exc)

        matches = storage.search_posts(
            query_text=question,
            query_embedding=query_embedding,
            chat_id=config.source_channel_id,
            top_k=12,
        )
        relevant_posts = [post for post, _ in matches]
        raw_answer = await summarizer.answer_question(question, relevant_posts)
        formatted = sanitize_telegram_html(raw_answer)
        chunks = split_telegram_message(formatted)
        if not chunks:
            raise RuntimeError("Formatted answer is empty")

        for chunk in chunks:
            await _send_chunk_safe(bot, config.owner_user_id, chunk)
    except Exception as exc:
        logger.exception("Failed to answer Knowledge Base question: %s", exc)
        await bot.send_message(
            chat_id=config.owner_user_id,
            text=(
                f"⚠️ Не вдалося обробити питання ({type(exc).__name__}). "
                "Спробуй ще раз трохи пізніше."
            ),
        )


def build_router(
    config: Config,
    storage: Storage,
    summarizer: GeminiSummarizer,
    scheduler: AsyncIOScheduler,
    summary_lock: asyncio.Lock,
) -> Router:
    """Create aiogram Router with channel post ingestion and owner-only DM commands."""
    router = Router()
    discovered_channels: set[int] = set()
    kyiv_tz = ZoneInfo(config.timezone)

    @router.channel_post()
    async def on_channel_post(message: Message, bot: Bot) -> None:
        chat_id = message.chat.id
        logger.info(
            "Received channel_post: chat_id=%s title=%r msg_id=%s",
            chat_id,
            message.chat.title,
            message.message_id,
        )
        if config.source_channel_id is not None and chat_id != config.source_channel_id:
            logger.info(
                "Ignored channel_post from chat_id=%s (configured SOURCE_CHANNEL_ID=%s)",
                chat_id,
                config.source_channel_id,
            )
            return

        if config.source_channel_id is None and chat_id not in discovered_channels:
            discovered_channels.add(chat_id)
            logger.info("Detected channel ID %s (%s)", chat_id, message.chat.title)
            try:
                await bot.send_message(
                    chat_id=config.owner_user_id,
                    text=(
                        "🔎 Зафіксовано перший пост із каналу!\n"
                        f"Назва: <b>{message.chat.title or 'без назви'}</b>\n"
                        f"<code>SOURCE_CHANNEL_ID={chat_id}</code>\n\n"
                        "Додай цей рядок у файл <code>.env</code> і перезапусти бота, "
                        "щоб слухати лише цей канал."
                    ),
                    parse_mode=ParseMode.HTML,
                )
            except Exception as exc:
                logger.warning("Could not notify owner about discovered channel ID: %s", exc)

        text = extract_post_text(message)
        if not text:
            return

        posted_at = message.date.astimezone(kyiv_tz).isoformat()
        link = build_channel_message_link(chat_id, message.message_id, message.chat.username)
        inserted = storage.save_post(
            chat_id=chat_id,
            message_id=message.message_id,
            posted_at=posted_at,
            text=text,
            message_link=link,
        )
        if inserted:
            logger.info("Saved post chat_id=%s msg_id=%s", chat_id, message.message_id)

    @router.message(F.chat.type.in_({ChatType.GROUP, ChatType.SUPERGROUP}))
    async def on_group_message_diag(message: Message) -> None:
        logger.info(
            "Received group message (not channel_post): chat_id=%s type=%s title=%r",
            message.chat.id,
            message.chat.type,
            message.chat.title,
        )

    @router.edited_channel_post()
    async def on_edited_channel_post(message: Message) -> None:
        chat_id = message.chat.id
        if config.source_channel_id is not None and chat_id != config.source_channel_id:
            return
        text = extract_post_text(message)
        if not text:
            return
        updated = storage.update_unsummarized_post(chat_id, message.message_id, text)
        if updated:
            logger.debug("Updated unsummarized post chat_id=%s msg_id=%s", chat_id, message.message_id)

    dm_filter = (F.chat.type == ChatType.PRIVATE) & (F.from_user.id == config.owner_user_id)

    @router.message(Command("start", "help"), dm_filter)
    async def cmd_help(message: Message) -> None:
        schedule_str = f"{config.schedule_hour:02d}:{config.schedule_minute:02d}"
        await message.answer(
            "👋 <b>Бот-підсумовувач та база знань готові до роботи</b>\n\n"
            f"Я зберігаю всі пости з твого каналу в базу ({storage.backend_name}) й щодня о "
            f"<b>{schedule_str} ({config.timezone})</b> надсилаю ранжований дайджест без змішування "
            "старого й нового контексту.\n\n"
            "<b>Команди:</b>\n"
            "• /sum — сформувати дайджест прямо зараз (для 20+ постів працює 2-етапний Map-Reduce)\n"
            "• /ask <i>питання</i> — пошук по всій базі постів і план дій (або просто напиши питання текстом сюди)\n"
            "• /status — черга постів, статистика бази знань і час наступного запуску\n"
            "• /reindex — доіндексувати старі пости для семантичного пошуку\n"
            "• /skip — пропустити поточну чергу (пересунути відсічку вперед без Gemini)",
            parse_mode=ParseMode.HTML,
        )

    @router.message(Command("status"), dm_filter)
    async def cmd_status(message: Message) -> None:
        pending = storage.count_unsummarized_posts(config.source_channel_id)
        total_cached = storage.count_total_posts(config.source_channel_id)
        embedded = storage.count_embedded_posts(config.source_channel_id)
        last = storage.get_last_summary()
        job = scheduler.get_job("daily_digest")
        next_run_text = (
            job.next_run_time.astimezone(kyiv_tz).strftime("%Y-%m-%d %H:%M %Z")
            if job and job.next_run_time
            else "не заплановано"
        )
        channel_text = (
            f"<code>{config.source_channel_id}</code>"
            if config.source_channel_id is not None
            else "<i>автовизначення (будь-який канал, де бот адмін)</i>"
        )

        if last:
            last_dt = datetime.fromisoformat(str(last["created_at"])).astimezone(kyiv_tz)
            last_text = (
                f"{last_dt.strftime('%Y-%m-%d %H:%M')} "
                f"({last['post_count']} постів, {last['trigger_type']})"
            )
        else:
            last_text = "ще не було"

        await message.answer(
            "📌 <b>Статус бота</b>\n\n"
            f"• База даних: <b>{storage.backend_name}</b>\n"
            f"• Усього в базі знань: <b>{total_cached}</b> (проіндексовано: <b>{embedded}</b>)\n"
            f"• Нових постів у черзі: <b>{pending}</b>\n"
            f"• Розмір пачки Map-Reduce: <b>{config.summary_batch_size}</b> постів\n"
            f"• Канал-джерело: {channel_text}\n"
            f"• Наступний автодайджест: <b>{next_run_text}</b>\n"
            f"• Останній дайджест: {last_text}\n"
            f"• Модель Gemini: <code>{config.gemini_model}</code>",
            parse_mode=ParseMode.HTML,
        )

    @router.message(Command("sum"), dm_filter)
    async def cmd_sum(message: Message, bot: Bot) -> None:
        await execute_summary(
            bot=bot,
            config=config,
            storage=storage,
            summarizer=summarizer,
            trigger_type="manual",
            summary_lock=summary_lock,
        )

    @router.message(Command("ask"), dm_filter)
    async def cmd_ask(message: Message, bot: Bot) -> None:
        raw_text = (message.text or "").strip()
        parts = raw_text.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            await message.answer(
                "Напиши питання після команди, наприклад:\n"
                "<code>/ask які B2B інструменти для автоматизації вже траплялись?</code>\n\n"
                "Або просто надішли питання звичайним повідомленням сюди в чат.",
                parse_mode=ParseMode.HTML,
            )
            return
        await execute_question(bot, config, storage, summarizer, parts[1].strip())

    @router.message(Command("reindex"), dm_filter)
    async def cmd_reindex(message: Message) -> None:
        await message.answer("⏳ Індексую старі пости без ембедингів (до 30 шт. за раз)...")
        indexed = await _backfill_embeddings(
            storage,
            summarizer,
            config.source_channel_id,
            limit=30,
        )
        total = storage.count_total_posts(config.source_channel_id)
        embedded = storage.count_embedded_posts(config.source_channel_id)
        await message.answer(
            f"✅ Проіндексовано нових постів: <b>{indexed}</b>.\n"
            f"Усього в базі знань: <b>{embedded}/{total}</b>.",
            parse_mode=ParseMode.HTML,
        )

    @router.message(Command("skip"), dm_filter)
    async def cmd_skip(message: Message) -> None:
        async with summary_lock:
            skipped = storage.mark_all_pending_as_skipped(config.source_channel_id)
        await message.answer(
            f"⏭ Пропущено постів: <b>{skipped}</b>. Точку відсічки оновлено.",
            parse_mode=ParseMode.HTML,
        )

    @router.message(dm_filter, F.text, ~F.text.startswith("/"))
    async def on_direct_question(message: Message, bot: Bot) -> None:
        question = (message.text or "").strip()
        if not question:
            return
        await execute_question(bot, config, storage, summarizer, question)

    return router


async def run_bot(config: Config) -> None:
    """Initialize dependencies, start daily scheduler and Telegram polling."""
    bot = Bot(token=config.telegram_bot_token)
    storage = Storage(
        config.db_path,
        turso_url=config.turso_database_url,
        turso_auth_token=config.turso_auth_token,
    )
    summarizer = GeminiSummarizer(
        api_key=config.gemini_api_key,
        model=config.gemini_model,
        fallback_model=config.gemini_fallback_model,
        embedding_model=config.gemini_embedding_model,
        batch_size=config.summary_batch_size,
    )
    summary_lock = asyncio.Lock()

    kyiv_tz = ZoneInfo(config.timezone)
    scheduler = AsyncIOScheduler(timezone=kyiv_tz)
    scheduler.add_job(
        execute_summary,
        trigger=CronTrigger(
            hour=config.schedule_hour,
            minute=config.schedule_minute,
            timezone=kyiv_tz,
        ),
        kwargs={
            "bot": bot,
            "config": config,
            "storage": storage,
            "summarizer": summarizer,
            "trigger_type": "scheduled",
            "summary_lock": summary_lock,
        },
        id="daily_digest",
        replace_existing=True,
        misfire_grace_time=3600,
    )

    dp = Dispatcher()
    dp.include_router(build_router(config, storage, summarizer, scheduler, summary_lock))

    try:
        await bot.set_my_commands(
            [
                BotCommand(command="sum", description="Сформувати дайджест по нових постах"),
                BotCommand(command="ask", description="Запитати базу знань (або просто напиши текст)"),
                BotCommand(command="status", description="Статус черги, бази знань і розкладу"),
                BotCommand(command="reindex", description="Доіндексувати старі пости для пошуку"),
                BotCommand(command="skip", description="Пропустити поточну чергу без Gemini"),
                BotCommand(command="help", description="Довідка по командах"),
            ]
        )
    except Exception as exc:
        logger.warning("Failed to set Telegram bot command menu: %s", exc)

    scheduler.start()
    logger.info(
        "Bot started. Backend=%s, Schedule=%02d:%02d %s, source_channel_id=%s, batch_size=%d",
        storage.backend_name,
        config.schedule_hour,
        config.schedule_minute,
        config.timezone,
        config.source_channel_id,
        config.summary_batch_size,
    )
    try:
        await dp.start_polling(
            bot,
            allowed_updates=["message", "channel_post", "edited_channel_post"],
        )
    finally:
        scheduler.shutdown(wait=False)
        await bot.session.close()
