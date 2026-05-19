import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher, types

from aiogram.dispatcher.filters.state import State, StatesGroup
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton, CallbackQuery, InputFile
from aiogram.contrib.middlewares.logging import LoggingMiddleware
from aiogram.contrib.fsm_storage.memory import MemoryStorage
from aiogram.dispatcher import FSMContext

import numpy as np

from tensorflow.keras.models import load_model

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

from config import BOT_TOKEN
TOKEN = BOT_TOKEN

logging.basicConfig(level=logging.INFO)
bot = Bot(token=TOKEN)

dp = Dispatcher(bot, storage=MemoryStorage())
dp.middleware.setup(LoggingMiddleware())

model = load_model("apartment_price_model.keras")

file = 'flats_cleaned.csv'
data = pd.read_csv(file)

class Datas(StatesGroup):
    region = State()
    rooms = State()
    floor = State()
    live_square = State()
    state_furniture = State()
    renovation = State()

    statistics = State()


def flat_to_input(region, rooms, floor, ls, sf, rf):
    is_first = 1 if floor == 1 else 0
    return np.array([[region, rooms, floor, is_first, ls, sf, rf]])
    




@dp.message_handler(commands=["start"])
async def cmd_start(message: types.Message):
    await message.answer(f"Hello <b>{message.from_user.first_name}</b>", parse_mode='HTML')


async def avg_price_by_region(bot, message_id, file, data) -> None:
    avg_price_by_region = data.groupby('region')['price'].mean().sort_values()

    plt.figure(figsize=(10, 6))
    sns.barplot(x=avg_price_by_region.index, y=avg_price_by_region.values)

    plt.title('Average price by region', fontsize=16)
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Average Price (tenge)', fontsize=10)
    plt.xticks(rotation=45, fontsize=10)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()    

    await bot.send_photo(chat_id=message_id, photo=InputFile(buf, "graph.png"))
    buf.close()

async def distribution_of_prices(bot, message_id, file, data):
    plt.figure(figsize=(10, 6))

    sns.histplot(data['price'], bins=50, kde=True, color='blue', edgecolor='black')  

    plt.title('Distribution of prices for apartments', fontsize=16)
    plt.xlabel('Price (tenge)', fontsize=12)
    plt.ylabel('Number of apartments', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.9) 
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()    

    await bot.send_photo(chat_id=message_id, photo=InputFile(buf, "graph.png"))
    buf.close()

async def distribution_of_rooms(bot, message_id, file, data):
    plt.figure(figsize=(10, 6))

    sns.histplot(data['rooms'], bins=40, kde=True, color='green', edgecolor='black')  

    plt.title('Distribution of rooms for apartments', fontsize=16)
    plt.xlabel('Number of rooms', fontsize=12)
    plt.ylabel('Number of apartments', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.9) 
    plt.xticks(range(int(data['rooms'].min()), int(data['rooms'].max()) + 1))
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()    

    await bot.send_photo(chat_id=message_id, photo=InputFile(buf, "graph.png"))
    buf.close()

async def percentage_of_renovations(bot, message_id, file, data):
    renovation_counts = data['renovation_is_fresh'].value_counts()

    labels = {
        False: 'Not Fresh',
        True: 'Fresh',
    }
    renovation_labels = [labels[i] for i in renovation_counts.index]

    plt.figure(figsize=(8, 5))
    plt.pie(renovation_counts, autopct='%1.1f%%', colors=['red', 'green'], startangle=30)
    plt.title('Percentage of renovated apartments', fontsize=16)
    plt.legend(renovation_labels, title="State", loc="upper left",bbox_to_anchor=(-0.3, 1), fontsize=7)

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()    

    await bot.send_photo(chat_id=message_id, photo=InputFile(buf, "graph.png"))
    buf.close()

async def percentage_of_furniture(bot, message_id, file, data):
    furniture_counts = data['state_furniture'].value_counts()

    labels = {
        0: 'No furniture',
        1: 'Partially furnished',
        2: 'Fully furnished'
    }
    furniture_labels = [labels[i] for i in furniture_counts.index]

    plt.figure(figsize=(8, 5))
    plt.pie(furniture_counts, autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999', '#99ff99'])
    plt.legend(furniture_labels, title="State", loc="upper left",bbox_to_anchor=(-0.3, 1), fontsize=7)

    plt.title('Percentage of apartments by furniture condition', fontsize=16)

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()    

    await bot.send_photo(chat_id=message_id, photo=InputFile(buf, "graph.png"))
    buf.close()

    


@dp.message_handler(commands=["statistics"])
async def cmd_statistics(message: types.Message):
    keyboard = InlineKeyboardMarkup()
    keyboard.add(InlineKeyboardButton(text="AVG", callback_data="avg"))
    keyboard.add(InlineKeyboardButton(text="DIST PRICE", callback_data="dist_price"))
    keyboard.add(InlineKeyboardButton(text="DIST ROOMS", callback_data="dist_rooms"))
    keyboard.add(InlineKeyboardButton(text="PERCENTAGE_AP", callback_data="percentage_ap"))
    keyboard.add(InlineKeyboardButton(text="PERCENTAGE_FURN", callback_data="percentage_furn"))

    await message.answer("Statistics", reply_markup=keyboard)
    await Datas.statistics.set()

@dp.callback_query_handler(state=Datas.statistics)
async def process_statistics(call : types.CallbackQuery, state: FSMContext):
    if call.data == 'avg':
        await avg_price_by_region(bot, call.message.chat.id, file, data)
        await state.finish()

    if call.data == 'dist_price':
        await distribution_of_prices(bot, call.message.chat.id, file, data)
        await state.finish()

    if call.data == 'dist_rooms':
        await distribution_of_rooms(bot, call.message.chat.id, file, data)
        await state.finish()

    if call.data == 'percentage_ap':
        await percentage_of_renovations(bot, call.message.chat.id, file, data)
        await state.finish()

    if call.data == 'percentage_furn':
        await percentage_of_furniture(bot, call.message.chat.id, file, data)
        await state.finish()



@dp.message_handler(commands=["predict"])
async def cmd_predict(message: types.Message):
    keyboard = InlineKeyboardMarkup(row_width=2)
    keyboard.row(InlineKeyboardButton(text="Алатауский", callback_data="Алатауский"),
                InlineKeyboardButton(text="Алмалинский", callback_data="Алмалинский")
    )
    keyboard.row(InlineKeyboardButton(text="Ауэзовский", callback_data="Ауэзовский"),
                InlineKeyboardButton(text="Бостандыкский", callback_data="Бостандыкский"))
    keyboard.row(InlineKeyboardButton(text="Медеуский", callback_data="Медеуский"),
                InlineKeyboardButton(text="Наурызбайский", callback_data="Наурызбайский"))
    keyboard.row(InlineKeyboardButton(text="Турксибский", callback_data="Турксибский"),
                InlineKeyboardButton(text="Жетысуский", callback_data="Жетысуский"))
    

    await message.answer("Выберите регион", reply_markup=keyboard)
    await Datas.region.set()

@dp.callback_query_handler(state=Datas.region)
async def process_region(call : types.CallbackQuery, state: FSMContext):
    selected_region = call.data
    await bot.send_message(call.message.chat.id, f"Вы выбрали регион: {selected_region}")
    await state.update_data(region=selected_region)

    await bot.send_message(call.from_user.id, "Введите количество комнат")
    await Datas.rooms.set()

@dp.message_handler(state=Datas.rooms)
async def process_rooms(message : types.Message, state: FSMContext):
    if message.text == '/cancel':
        await message.answer("Отменено")
        await state.finish()

    rooms = int(message.text)
    await state.update_data(rooms=rooms)

    await message.answer("Введите этаж")
    await Datas.floor.set()

@dp.message_handler(state=Datas.floor)
async def process_floor(message : types.Message, state: FSMContext):
    if message.text == '/cancel':
        await message.answer("Отменено")
        await state.finish()

    floor = int(message.text)
    await state.update_data(floor=floor)

    await message.answer("Введите жилую площадь")
    await Datas.live_square.set()

@dp.message_handler(state=Datas.live_square)
async def process_live_square(message : types.Message, state: FSMContext):
    if message.text == '/cancel':
        await message.answer("Отменено")
        await state.finish()

    live_square = int(message.text)
    await state.update_data(ls=live_square)

    keyboard = InlineKeyboardMarkup(row_width=2)
    keyboard.add(InlineKeyboardButton(text="Полностью", callback_data="1"))
    keyboard.add(InlineKeyboardButton(text="Частично", callback_data="0"))
    keyboard.add(InlineKeyboardButton(text="Без мебели", callback_data="-1"))
    keyboard.add(InlineKeyboardButton(text="Отменить", callback_data="cancel"))

    await message.answer("Введите состояние мебели", reply_markup=keyboard)
    await Datas.state_furniture.set()

@dp.callback_query_handler(state=Datas.state_furniture)
async def process_state_furniture(call : types.CallbackQuery, state: FSMContext):
    if call.data == 'cancel':
        await bot.send_message(call.message.chat.id, "Отменено")
        await state.finish()

    if call.data == '-1':
        await bot.send_message(call.message.chat.id, "Вы выбрали состояние мебели: Без мебели")
    elif call.data == '0':
        await bot.send_message(call.message.chat.id, "Вы выбрали состояние мебели: Частично")
    else:
        await bot.send_message(call.message.chat.id, "Вы выбрали состояние мебели: Полностью")

    state_furniture = int(call.data)
    await state.update_data(sf=state_furniture)

    keyboard = InlineKeyboardMarkup(row_width=2)
    keyboard.add(InlineKeyboardButton(text="Да", callback_data="1"))
    keyboard.add(InlineKeyboardButton(text="Нет", callback_data="0"))
    keyboard.add(InlineKeyboardButton(text="Отменить", callback_data="cancel"))

    await bot.send_message(call.from_user.id, "Ремонт должен быть свежим?", reply_markup=keyboard)
    await Datas.renovation.set()

@dp.callback_query_handler(state=Datas.renovation)
async def process_renovation(call : types.CallbackQuery, state: FSMContext):
    if call.data == 'cancel':
        await bot.send_message(call.message.chat.id, "Отменено")
        await state.finish()

    if call.data == '0':
        await bot.send_message(call.message.chat.id, "Вы выбрали: Нет")
    else:
        await bot.send_message(call.message.chat.id, "Вы выбрали: Да")

    renovation = int(call.data)
    await state.update_data(renovation=renovation)

    regions = {
        'Медеуский' : 1.0,
        'Алмалинский' : 0.85,
        'Жетысуский' : 0.87,
        'Бостандыкский' : 0.9,
        'Турксибский' : 0.85,
        'Алатауский' : 0.74,
        'Ауэзовский' : 0.74,
        'Наурызбайский' : 0.74
    }

    data = await state.get_data()
    region = regions[data.get("region")]
    rooms = data.get("rooms")/14
    floor = data.get("floor")/36
    ls = data.get("ls")/676
    sf = data.get("sf")
    rf = data.get("renovation")
    
    data_to_predict = flat_to_input(region, rooms, floor, ls, sf, rf)

    prediction = model.predict(data_to_predict)
    prediction = prediction[0][0]*3021623

    state_furniture = "Полностью"

    if sf == 0:
        state_furniture = "Частично"
    if sf == -1:
        state_furniture = "Без мебели"

    await bot.send_message(call.from_user.id, f"""
Регион: {data.get("region")}
Количество комнат: {data.get("rooms")}
Этаж: {data.get("floor")}
Жилая площадь: {data.get("ls")}
Состояние мебели: {state_furniture}
Состояние ремонта: {'Свежий' if data.get("renovation") == 1 else 'Старый'}
Предсказанная стоимость квартиры: {int(prediction//1)}₸
Квартира вам выйдет в: [{int(prediction*0.95//1000*1000)}, {int(prediction*1.05//1000*1000)}] ₸""")
    await state.finish()

async def main():
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())