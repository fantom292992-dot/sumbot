"""Gemini API integration: Map-Reduce summarization, embeddings, and Knowledge Base Q&A."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from google import genai
from google.genai import types

from src.storage import StoredPost

logger = logging.getLogger(__name__)

MAX_PROMPT_CHARS = 400_000
MAX_EMBED_CHARS = 8_000

SYSTEM_PROMPT = """Ти — тверезий, скептичний стратегічний аналітик IT-ринку, стартапів і B2B-можливостей.
Твій користувач — розробник сайтів і Telegram-ботів із України (вже має працюючого Telegram-бота на ~100 користувачів і шукає реальні шляхи до монетизації).
Користувач отримує багато новин з американських IT/стартап-джерел (які заходять в наш регіон із затримкою 1–3 тижні) і хоче встигати першим бачити робочі «вікна можливостей», але БЕЗ рожевих окулярів і хайпу.

Твоє завдання — проаналізувати надану пачку нових англомовних повідомлень і видати об'єктивний, практичний дайджест УКРАЇНСЬКОЮ мовою так, щоб користувач НЕ втратив жодної потенційно цікавої теми.

ПРАВИЛА АНАЛІЗУ ТА ФІЛЬТРАЦІЇ:
1. Мова відповіді — виключно українська (залишай англійською лише усталені терміни: SaaS, B2B, API, MVP, AI, Bot, SEO тощо, а також назви продуктів).
2. Об'єднуй дублікати: якщо кілька постів описують одну й ту саму новину, реліз або тренд, зливай їх в один пункт і додай усі посилання на джерела.
3. Не викидай цікаві проєкти, інструменти чи новини! Відсіюй ТІЛЬКИ відвертий спам, реферальну рекламу, промокоди й порожні мотиваційні пости без фактів. Усе інше має потрапити або в основний рейтинг, або в короткий список наприкінці.
4. Анти-хайп і «червоний океан»: НЕ став на високі місця банальні й перегріті тренди (наприклад, загальні «AI-агенти для бізнесу» чи «ще один чат-бот»), якщо там немає конкретної вузької ніші, нової технічної механіки або переваги першопрохідця.
5. Без притягування за вуха: якщо новина про пет-проєкт, експеримент або консольну іграшку не несе прямого заробітку в Telegram-ботах чи сайтах — НЕ вигадуй штучних порад на кшталт «додайте міні-гру у свого бота». Краще чесно перенеси такий пункт у блок «Інше за період».
6. Фокус для основного рейтингу (від #1 — найперспективнішого, до #N — менш перспективного):
   - нові інструменти, API, фреймворки та технологічні зміни, де реально заробити першим;
   - вузькі B2B-проблеми, які можна швидко закрити сайтом, вебсервісом або Telegram-ботом;
   - робочі бізнес-моделі із США, які можна локалізувати або адаптувати під наш ринок чи глобальний niche SaaS.
7. НІКОЛИ не вигадуй URL-адреси. Використовуй лише ті посилання, які реально є у вхідних даних.

ФОРМАТ ВІДПОВІДІ (СТРОГО Telegram HTML):
Використовуй ТІЛЬКИ теги <b>, <i>, <code>, <a href="URL">...</a>.
НЕ використовуй Markdown (**жирний**, ### заголовки, ```блоки```) та не використовуй <p>, <ul>, <li>, <br>, <h1>-<h6>.

Почни дайджест з одного короткого заголовка:
<b>📊 Дайджест IT та стартап-можливостей</b>
<i>Проаналізовано постів: {кількість}. У топі: {кількість}. Інше коротко: {кількість}.</i>

Далі — основний рейтинг (лише ті теми, де є реальна практична або комерційна перспектива, від #1 до #N):

<b>#1. Коротка влучна назва</b>
<b>Суть:</b> 1–2 чіткі речення без води.
<b>Чому це перспективно:</b> конкретна перевага для розробника сайтів/ботів, вузького B2B або ранньої монетизації / локалізації.
<b>Ризики / тверезий погляд:</b> 1–2 речення чесної критики (перегріта конкуренція, проблема холодного старту, складність продажу, чи справді клієнти за це платять).
<b>Що робити:</b> 2–3 конкретні речення: як саме це застосувати у своїй роботі, який MVP/послугу запропонувати чи як дешево перевірити попит.
<b>Джерела:</b> <a href="...">посилання</a> (або «без зовнішніх посилань», якщо їх не було)

Наприкінці ОБОВ'ЯЗКОВО додай секцію для всіх інших тем, інструментів і новин із цієї пачки (які не увійшли в топ-рейтинг, але не є спамом — наприклад, загальні AI-новини, пет-проєкти, нові релізи), щоб користувач сам міг помітити приховану можливість:

<b>📋 Інше за період (коротко)</b>
• <b>Назва:</b> 1 змістовне речення про суть + <a href="...">посилання</a>

Якщо у вхідній пачці не виявилося жодної змістовної новини (суцільний спам/реклама), чесно напиши про це в 2–3 реченнях."""

MAP_SYSTEM_PROMPT = """Ти — уважний аналітик-екстрактор IT-новин.
Твоє завдання на цьому етапі — НЕ пропустити жодної змістовної теми, інструменту, стартапу, API, B2B-проблеми, кейсу монетизації або цікавого pet-проєкту з невеликої пачки постів.

Правила:
1. Відкидай ТІЛЬКИ відвертий спам, рекламу, промокоди й порожні пости без фактів.
2. Якщо всередині пачки кілька постів про одне й те саме — об'єднай їх в один запис і збережи всі URL.
3. НЕ вигадуй URL. Копіюй лише реальні посилання з постів.
4. Пиши стисло українською. Для КОЖНОЇ знайденої теми видай компактну картку у форматі:
- НАЗВА: ...
  СУТЬ: 1–2 речення з конкретними фактами/цифрами.
  ПОТЕНЦІАЛ: 1 речення (чи є реальний шанс заробітку/B2B/інструменту для розробника сайтів і ботів, чи це просто цікавий реліз/експеримент).
  ПОСИЛАННЯ: усі реальні URL через кому (або «немає»).

Якщо в пачці лише спам — напиши: «У пачці немає змістовних тем.»"""

REDUCE_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n\nДОДАТКОВА ІНСТРУКЦІЯ ДЛЯ ЗВЕДЕННЯ БАТЧІВ:\n"
    "Тобі передано попередньо витягнуті картки УСІХ тем із великої кількості постів (розбитих на пачки).\n"
    "1. Обов'язково об'єднай дублікати, які повторюються між різними пачками.\n"
    "2. НЕ лінуйся і не обмежуйся 3–4 пунктами, якщо серед пачок реально є 6–12 сильних і різних ідей.\n"
    "3. КОЖНА решта змістовних тем із пачок, яка не потрапила в основний рейтинг, ОБОВ'ЯЗКОВО має потрапити в блок «📋 Інше за період (коротко)» (по 1 реченню + посилання), щоб нічого не загубилося."
)

QA_SYSTEM_PROMPT = """Ти — персональний технічний і бізнес-асистент розробника сайтів і Telegram-ботів (Україна).
У тебе є доступ до бази знань — збережених постів з американських IT/стартап-каналів користувача.

Твоє завдання — відповісти на конкретне питання користувача УКРАЇНСЬКОЮ мовою.

ПРАВИЛА:
1. Спочатку спирайся на надані пости з бази знань. Якщо в них є релевантні інструменти, кейси, підходи чи ідеї — обов'язково згадай їх і дай клікабельні посилання <a href="URL">...</a> (тільки реальні URL із наданих постів!).
2. Якщо серед наданих постів немає прямого збігу з питанням — ЧЕСНО напиши про це першим рядком («У збережених постах каналу цієї теми ще не було»), а далі все одно дай тверезу практичну пораду від себе, чітко відділивши її.
3. Будь конкретним, критичним і без води.

ФОРМАТ ВІДПОВІДІ (СТРОГО Telegram HTML — тільки <b>, <i>, <code>, <a href="URL">...</a>, без Markdown):

<b>🔎 Що вже було в базі каналу:</b>
Коротко по суті знайдених постів + посилання (або чесно вкажи, що поки не траплялося).

<b>🚀 З чого почати:</b>
1–2 чіткі перші кроки, які можна зробити вже сьогодні.

<b>🛠 Що зробити (покроковий план):</b>
• Крок 1...
• Крок 2...
• Крок 3...

<b>⚠️ На що звернути увагу (ризики):</b>
1–2 речення тверезої критики, щоб не витратити час дарма."""


def build_user_prompt(posts: list[StoredPost]) -> str:
    """Serialize unsummarized posts into a structured prompt for Gemini."""
    parts: list[str] = [
        f"Нижче наведено {len(posts)} нових повідомлень, що надійшли після попереднього дайджесту.\n"
    ]
    total_chars = len(parts[0])
    included_count = 0

    for idx, post in enumerate(posts, start=1):
        link_line = f"Посилання на пост: {post.message_link}\n" if post.message_link else ""
        block = (
            f"--- ПОСТ #{idx} (msg_id={post.message_id}, час={post.posted_at}) ---\n"
            f"{link_line}"
            f"{post.text.strip()}\n\n"
        )
        if total_chars + len(block) > MAX_PROMPT_CHARS:
            parts.append(
                f"[Примітка: досягнуто ліміт розміру промпту; включено {included_count} із {len(posts)} постів.]\n"
            )
            break
        parts.append(block)
        total_chars += len(block)
        included_count += 1

    return "".join(parts)


def build_batch_map_prompt(posts: list[StoredPost], batch_idx: int, total_batches: int) -> str:
    """Serialize a single Map batch of posts."""
    header = (
        f"Пачка {batch_idx} із {total_batches} ({len(posts)} постів). "
        "Витягни УСІ змістовні теми з цієї пачки:\n\n"
    )
    return header + build_user_prompt(posts)


def build_reduce_prompt(batch_summaries: list[str], total_posts: int) -> str:
    """Combine Map extractions from all batches for final Reduce synthesis."""
    parts = [
        f"Загалом проаналізовано {total_posts} постів у {len(batch_summaries)} пачках.\n"
        "Нижче зібрано всі витягнуті теми з кожної пачки. Зведи їх у фінальний структурований дайджест:\n\n"
    ]
    for idx, summary in enumerate(batch_summaries, start=1):
        parts.append(f"=== РЕЗУЛЬТАТ ПАЧКИ {idx}/{len(batch_summaries)} ===\n{summary.strip()}\n\n")
    return "".join(parts)


def build_qa_prompt(question: str, relevant_posts: list[StoredPost]) -> str:
    """Build a Knowledge Base Q&A prompt from the user's question and retrieved posts."""
    parts = [f"ПИТАННЯ КОРИСТУВАЧА:\n{question.strip()}\n\n"]
    if not relevant_posts:
        parts.append("ЗНАЙДЕНІ ПОСТИ В БАЗІ КАНАЛУ: (релевантних постів не знайдено)\n")
    else:
        parts.append(f"ЗНАЙДЕНІ РЕЛЕВАНТНІ ПОСТИ З БАЗИ КАНАЛУ ({len(relevant_posts)} шт.):\n\n")
        for idx, post in enumerate(relevant_posts, start=1):
            link_line = f"Посилання на пост: {post.message_link}\n" if post.message_link else ""
            parts.append(
                f"--- ПОСТ #{idx} (дата={post.posted_at}, msg_id={post.message_id}) ---\n"
                f"{link_line}"
                f"{post.text.strip()[:2500]}\n\n"
            )
    return "".join(parts)


class GeminiSummarizer:
    """Handles single-pass & Map-Reduce summarization, embeddings, and Knowledge Base Q&A."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-flash-lite",
        fallback_model: str | None = "gemini-3.5-flash-lite",
        embedding_model: str = "gemini-embedding-001",
        batch_size: int = 20,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._fallback_model = fallback_model if fallback_model != model else None
        self._active_model = model
        self._embedding_model = embedding_model
        self._batch_size = max(5, batch_size)
        self._client = client if client is not None else genai.Client(api_key=api_key)
        self._embedding_lock = asyncio.Lock()
        self._last_embedding_at: float | None = None

    def _generate_sync(
        self,
        model: str,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.3,
        max_output_tokens: int = 8192,
    ) -> str:
        response = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        text = getattr(response, "text", None)
        if not text or not text.strip():
            raise RuntimeError("Gemini returned an empty response")
        return text.strip()

    @staticmethod
    def _can_fallback(exc: Exception) -> bool:
        """Use the alternate model only for capacity or quota failures."""
        status_code = getattr(exc, "code", None)
        return isinstance(status_code, int) and (status_code == 429 or status_code >= 500)

    async def _generate_with_retries(
        self,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.3,
        max_output_tokens: int = 8192,
    ) -> str:
        retry_delays = (2.0, 4.0)
        active_model = self._active_model
        models = [active_model]
        if active_model == self._model and self._fallback_model:
            models.append(self._fallback_model)

        last_error: Exception | None = None
        for model_idx, model in enumerate(models):
            for attempt in range(len(retry_delays) + 1):
                try:
                    result = await asyncio.to_thread(
                        self._generate_sync,
                        model,
                        prompt,
                        system_instruction,
                        temperature,
                        max_output_tokens,
                    )
                    if model != self._model:
                        self._active_model = model
                    return result
                except Exception as exc:
                    last_error = exc
                    if attempt < len(retry_delays):
                        delay = retry_delays[attempt]
                        logger.warning(
                            "Gemini model %s failed (attempt %d/%d): %s. Retrying in %.1fs",
                            model,
                            attempt + 1,
                            len(retry_delays) + 1,
                            exc,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue

                    can_try_fallback = (
                        model_idx == 0
                        and len(models) > 1
                        and self._can_fallback(exc)
                    )
                    if can_try_fallback:
                        logger.warning(
                            "Gemini model %s remains unavailable; switching this request to %s.",
                            model,
                            models[1],
                        )
                        break

                    raise RuntimeError(
                        f"Gemini request failed for model {model} after retries: {exc}"
                    ) from exc

        raise RuntimeError(f"Gemini request failed after retries: {last_error}") from last_error

    async def summarize(self, posts: list[StoredPost]) -> str:
        """Analyze and rank posts; uses 2-stage Map-Reduce automatically for large batches."""
        if not posts:
            raise ValueError("Cannot summarize an empty list of posts")

        if len(posts) <= self._batch_size:
            prompt = build_user_prompt(posts)
            return await self._generate_with_retries(prompt, SYSTEM_PROMPT)

        batches = [
            posts[idx : idx + self._batch_size]
            for idx in range(0, len(posts), self._batch_size)
        ]
        total_batches = len(batches)
        logger.info(
            "Running Map-Reduce summarization: %d posts in %d batches (batch_size=%d).",
            len(posts),
            total_batches,
            self._batch_size,
        )

        extracted_batches: list[str] = []
        for idx, batch in enumerate(batches, start=1):
            map_prompt = build_batch_map_prompt(batch, idx, total_batches)
            extracted = await self._generate_with_retries(
                map_prompt,
                MAP_SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=4096,
            )
            extracted_batches.append(extracted)
            if idx < total_batches:
                await asyncio.sleep(0.5)

        reduce_prompt = build_reduce_prompt(extracted_batches, len(posts))
        return await self._generate_with_retries(
            reduce_prompt,
            REDUCE_SYSTEM_PROMPT,
            temperature=0.3,
            max_output_tokens=8192,
        )

    def _embed_sync(self, text: str) -> list[float]:
        response = self._client.models.embed_content(
            model=self._embedding_model,
            contents=text[:MAX_EMBED_CHARS],
        )
        embeddings = getattr(response, "embeddings", None)
        if not embeddings:
            raise RuntimeError("Gemini returned empty embeddings")
        values = getattr(embeddings[0], "values", None)
        if not values:
            raise RuntimeError("Gemini embedding vector is empty")
        return [float(v) for v in values]

    async def embed_text(self, text: str) -> list[float]:
        """Compute a dense vector embedding for semantic search."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot embed empty text")

        retry_delays = (1.5, 3.0)
        last_error: Exception | None = None
        async with self._embedding_lock:
            for attempt in range(len(retry_delays) + 1):
                if self._last_embedding_at is not None:
                    loop = asyncio.get_running_loop()
                    wait = 2.0 - (loop.time() - self._last_embedding_at)
                    if wait > 0:
                        await asyncio.sleep(wait)
                try:
                    result = await asyncio.to_thread(self._embed_sync, cleaned)
                    self._last_embedding_at = asyncio.get_running_loop().time()
                    return result
                except Exception as exc:
                    last_error = exc
                    self._last_embedding_at = asyncio.get_running_loop().time()
                    if self._can_fallback(exc) and getattr(exc, "code", None) == 429:
                        break
                    if attempt < len(retry_delays):
                        await asyncio.sleep(retry_delays[attempt])
        raise RuntimeError(f"Gemini embedding failed after retries: {last_error}") from last_error

    async def answer_question(self, question: str, relevant_posts: list[StoredPost]) -> str:
        """Answer a user question grounded in retrieved Knowledge Base posts."""
        prompt = build_qa_prompt(question, relevant_posts)
        return await self._generate_with_retries(
            prompt,
            QA_SYSTEM_PROMPT,
            temperature=0.3,
            max_output_tokens=4096,
        )
