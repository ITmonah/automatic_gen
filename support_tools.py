from datetime import date, timedelta

from jsonschema import Draft202012Validator


class ToolError(ValueError):
    pass


class ToolExecutionError(ToolError):
    pass


PRODUCTS = {
    "kettle-k100": {
        "name": "Электрочайник K100",
        "specs": "Объём 1,7 л, отключение при закипании.",
        "warranty_days": 365,
    },
    "blender-b200": {
        "name": "Погружной блендер B200",
        "specs": "Мощность 600 Вт, две скорости.",
        "warranty_days": 365,
    },
    "vacuum-v300": {
        "name": "Пылесос V300",
        "specs": "Контейнер для пыли 2 л, фильтр HEPA.",
        "warranty_days": 730,
    },
}

POLICIES = {
    "defect": "Для разбора неисправности попросить артикул, дату покупки и описание симптомов, если этих данных нет.",
    "warranty_active": "Попросить подготовить подтверждение покупки и обратиться в поддержку для диагностики. После диагностики оператор сообщит варианты обслуживания.",
    "warranty_expired": "Сообщить, что срок по каталогу истёк, и предложить уточнить варианты диагностики и ремонта у сервисного центра.",
}

def get_product(product_id: str) -> dict:
    """Возвращает название, характеристики и длительность гарантии по артикулу техники."""
    if product_id not in PRODUCTS:
        raise ToolError("Товар не найден")
    return {"product_id": product_id, **PRODUCTS[product_id]}


def get_support_policy(topic: str) -> dict[str, str]:
    """Возвращает порядок действий при неисправности или после проверки срока гарантии."""
    if topic not in POLICIES:
        raise ToolError("Правило поддержки не найдено")
    return {"topic": topic, "policy": POLICIES[topic]}


def parse_date(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except (ValueError, TypeError) as error:
        raise ToolError("Укажи существующую дату в формате ГГГГ-ММ-ДД") from error
    if parsed.isoformat() != value:
        raise ToolError("Укажи дату в формате ГГГГ-ММ-ДД")
    return parsed


def check_warranty(
    product_id: str,
    purchase_date: str | None = None,
    check_date: str | None = None,
) -> dict[str, str]:
    """Проверяет срок гарантии по артикулу и дате покупки."""
    product = get_product(product_id)
    checked = date.today() if check_date is None else parse_date(check_date)
    if purchase_date is None:
        return {"status": "unknown", "reason": "Нужна дата покупки."}
    purchased = parse_date(purchase_date)
    if checked < purchased:
        raise ToolError("Дата проверки раньше даты покупки")
    try:
        last_day = purchased + timedelta(days=product["warranty_days"] - 1)
    except OverflowError as error:
        raise ToolError("Дата окончания гарантии выходит за допустимый диапазон") from error
    return {"status": "active" if checked <= last_day else "expired", "last_day": last_day.isoformat()}


PRODUCT_ID = {
    "type": "string", "minLength": 1, "maxLength": 40,
    "pattern": "^[a-z0-9]+(?:-[a-z0-9]+)*$",
    "description": "Артикул из отзыва. Буквы в нижнем регистре, цифры и дефисы.",
}
DATE = {"type": "string", "maxLength": 10, "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"}
TOOL_FUNCTIONS = {
    "get_product": get_product,
    "get_support_policy": get_support_policy,
    "check_warranty": check_warranty,
}


def tool_schema(name, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOL_FUNCTIONS[name].__doc__,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool_schema("get_product", {"product_id": PRODUCT_ID}, ["product_id"]),
    tool_schema("get_support_policy", {"topic": {"type": "string", "enum": list(POLICIES)}}, ["topic"]),
    tool_schema("check_warranty", {
        "product_id": PRODUCT_ID,
        "purchase_date": {**DATE, "description": "Дата покупки ГГГГ-ММ-ДД. Пропусти поле, если дата неизвестна."},
        "check_date": {**DATE, "description": "Дата проверки ГГГГ-ММ-ДД. Пропусти поле для проверки на сегодня."},
    }, ["product_id"]),
]

VALIDATORS = {
    item["function"]["name"]: Draft202012Validator(item["function"]["parameters"])
    for item in TOOLS
}
ARGUMENT_ERRORS = {
    "required": "пропущено обязательное поле",
    "additionalProperties": "переданы лишние поля",
    "type": "неверный тип",
    "enum": "значение вне списка",
    "minLength": "пустая строка",
    "maxLength": "строка слишком длинная",
    "pattern": "неверный формат",
}


def call_support_tool(name, arguments):
    if not isinstance(name, str) or name not in TOOL_FUNCTIONS:
        raise ToolError("Инструмент не разрешён")
    error = next(VALIDATORS[name].iter_errors(arguments), None)
    if error is not None:
        field = error.path[0] if error.path else "аргументы"
        reason = ARGUMENT_ERRORS.get(error.validator, "нарушена схема")
        raise ToolError(f"Некорректный вызов ({field}) — {reason}")
    try:
        return TOOL_FUNCTIONS[name](**arguments)
    except ToolError:
        raise
    except Exception as error:
        raise ToolExecutionError("Не удалось выполнить инструмент") from error
