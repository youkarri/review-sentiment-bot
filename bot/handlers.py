import asyncio
import tempfile
from pathlib import Path

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    Message,
)

from bot import db
from bot.analytics import (
    MODES,
    build_report,
    filter_items,
    make_chart,
    make_csv,
    make_review_csv,
)
from bot.config import CONFIDENCE_THRESHOLD, MAX_FILE_SIZE, MAX_REVIEWS
from bot.pipeline import run_analysis
from ml import analytics as ml_analytics   # модуль Марии
from ml.sentiment import LABEL_RU, predict

router = Router()


# ---------- вспомогательные функции ----------

def keyboard(upload_id: int, mode: str) -> InlineKeyboardMarkup:
    """Кнопки под диаграммой: режим просмотра и выгрузка CSV."""
    modes = [
        InlineKeyboardButton(
            text=("• " if key == mode else "") + title,
            callback_data=f"v:{upload_id}:{key}",
        )
        for key, title in MODES.items()
    ]
    files = [
        InlineKeyboardButton(text="CSV: результаты", callback_data=f"r:{upload_id}:{mode}"),
        InlineKeyboardButton(text="CSV: на проверку", callback_data=f"l:{upload_id}"),
    ]
    return InlineKeyboardMarkup(inline_keyboard=[modes, files])


async def render(items, mode, title):
    chart = await asyncio.to_thread(make_chart, items, mode, LABEL_RU)
    caption = build_report(items, mode, LABEL_RU, title)[:1024]  # лимит подписи Telegram
    return BufferedInputFile(chart, filename="analytics.png"), caption


async def send_report(message: Message, upload_id: int, items, mode: str, title: str):
    photo, caption = await render(items, mode, title)
    await message.answer_photo(photo, caption=caption, reply_markup=keyboard(upload_id, mode))


# ---------- команды ----------

@router.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "Привет! Я анализирую тональность отзывов.\n"
        "Пришли текст отзыва или файл .txt / .csv с отзывами, и я пришлю аналитику."
    )


@router.message(Command("help"))
async def cmd_help(message: Message):
    await message.answer(
        "Команды:\n"
        "/start - начать работу\n"
        "/help - справка\n"
        "/stats - статистика по всей твоей истории\n\n"
        "Отправь текст отзыва или файл:\n"
        ".txt - один отзыв на строку\n"
        ".csv - столбец text (или отзыв) и, по желанию, rating (или оценка)\n\n"
        "В ответ на файл придёт диаграмма и отчёт. Кнопки под ними:\n"
        "Все / Уверенные / Неуверенные - режим просмотра\n"
        "CSV: результаты - таблица с результатами\n"
        f"CSV: на проверку - отзывы с уверенностью ниже {CONFIDENCE_THRESHOLD:.0%} "
        "для ручного просмотра"
    )


@router.message(Command("stats"))
async def cmd_stats(message: Message):
    uid = message.from_user.id
    data = db.load_items(uid, 0)
    if data is None or not data[1]:
        await message.answer("История пока пуста. Отправь отзыв или файл.")
        return
    title, items = data
    await send_report(message, 0, items, "all", title)
    uploads = db.list_uploads(uid)
    if uploads:
        lines = ["Последние файлы:"]
        for up_id, name, created, n in uploads:
            lines.append(f"№{up_id}: {name} - {n} отзывов ({created[:16]})")
        await message.answer("\n".join(lines))


# ---------- файлы и текст ----------

@router.message(F.document)
async def handle_document(message: Message, bot: Bot):
    doc = message.document
    name = (doc.file_name or "").lower()
    if not name.endswith((".txt", ".csv")):
        await message.answer("Поддерживаются только файлы .txt и .csv.")
        return
    if doc.file_size and doc.file_size > MAX_FILE_SIZE:
        await message.answer("Файл слишком большой (максимум 1 МБ).")
        return

    # загрузчик Марии читает файл с диска, поэтому сохраняем во временную папку
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("reviews" + Path(name).suffix)
        await bot.download(doc, destination=path)
        try:
            texts, ratings = ml_analytics.load_reviews_with_ratings(path)
        except ValueError as e:
            await message.answer(f"Не удалось прочитать файл: {e}")
            return

    note = ""
    if len(texts) > MAX_REVIEWS:
        texts = texts[:MAX_REVIEWS]
        ratings = ratings[:MAX_REVIEWS] if ratings is not None else None
        note = f"Обработаны первые {MAX_REVIEWS} отзывов."

    await message.answer(f"Анализирую отзывов: {len(texts)}...")
    items, ml_result = await asyncio.to_thread(run_analysis, texts, ratings)

    uid = message.from_user.id
    upload_id = db.create_upload(uid, doc.file_name or name)
    db.save_reviews(upload_id, uid, items)

    await send_report(message, upload_id, items, "all", f"Файл: {doc.file_name or name}")
    if ml_result is not None:
        await message.answer(ml_analytics.format_report(ml_result))
    if note:
        await message.answer(note)


@router.message()
async def handle_text(message: Message):
    if not message.text:
        await message.answer("Пожалуйста, отправь текст или файл .txt / .csv.")
        return
    label, confidence = predict(message.text)
    uid = message.from_user.id
    upload_id = db.create_upload(uid, "(сообщение)", source="text")
    db.save_reviews(upload_id, uid, [(message.text, label, float(confidence), None, label)])

    answer = (
        f"Тональность: {LABEL_RU.get(label, label)}\n"
        f"Уверенность: {confidence:.0%}"
    )
    if confidence < CONFIDENCE_THRESHOLD:
        answer += "\nУверенность низкая, результат стоит проверить вручную."
    await message.answer(answer)


# ---------- кнопки ----------

@router.callback_query(F.data.startswith("v:"))
async def on_view(call: CallbackQuery):
    """Переключение режима: все / уверенные / неуверенные."""
    _, upload_id, mode = call.data.split(":")
    data = db.load_items(call.from_user.id, int(upload_id))
    if data is None or mode not in MODES:
        await call.answer("Загрузка не найдена", show_alert=True)
        return
    title, items = data
    photo, caption = await render(items, mode, title)
    try:
        await call.message.edit_media(
            InputMediaPhoto(media=photo, caption=caption),
            reply_markup=keyboard(int(upload_id), mode),
        )
    except TelegramBadRequest:
        pass  # режим не изменился
    await call.answer()


@router.callback_query(F.data.startswith("r:"))
async def on_results_csv(call: CallbackQuery):
    """CSV с результатами в выбранном режиме."""
    _, upload_id, mode = call.data.split(":")
    data = db.load_items(call.from_user.id, int(upload_id))
    if data is None or mode not in MODES:
        await call.answer("Загрузка не найдена", show_alert=True)
        return
    items = filter_items(data[1], mode)
    if not items:
        await call.answer("В этом режиме отзывов нет", show_alert=True)
        return
    file = BufferedInputFile(make_csv(items, LABEL_RU), filename="results.csv")
    await call.message.answer_document(
        file, caption=f"Результаты анализа ({MODES[mode].lower()}): {len(items)} отзывов"
    )
    await call.answer()


@router.callback_query(F.data.startswith("l:"))
async def on_review_csv(call: CallbackQuery):
    """CSV с неуверенными отзывами для ручной проверки."""
    _, upload_id = call.data.split(":")
    data = db.load_items(call.from_user.id, int(upload_id))
    if data is None:
        await call.answer("Загрузка не найдена", show_alert=True)
        return
    low = filter_items(data[1], "low")
    if not low:
        await call.answer("Неуверенных отзывов нет", show_alert=True)
        return
    file = BufferedInputFile(make_review_csv(data[1], LABEL_RU), filename="to_review.csv")
    await call.message.answer_document(
        file,
        caption=(
            f"Отзывы с уверенностью ниже {CONFIDENCE_THRESHOLD:.0%}: {len(low)}. "
            "Заполните столбец «ваша_метка»."
        ),
    )
    await call.answer()
