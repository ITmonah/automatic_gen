from datetime import date, timedelta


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
        raise ValueError(f"Товар {product_id} не найден")
    return {"product_id": product_id, **PRODUCTS[product_id]}


def get_support_policy(topic: str) -> dict[str, str]:
    """Возвращает порядок действий при неисправности или после проверки срока гарантии."""
    if topic not in POLICIES:
        raise ValueError(f"Для темы {topic} нет правила поддержки")
    return {"topic": topic, "policy": POLICIES[topic]}


def check_warranty(
    product_id: str,
    purchase_date: str | None = None,
    check_date: str | None = None,
) -> dict[str, str]:
    """Проверяет срок гарантии по артикулу и дате покупки."""
    product = get_product(product_id)
    if purchase_date is None:
        return {"status": "unknown", "reason": "Нужна дата покупки."}
    try:
        purchased = date.fromisoformat(purchase_date)
        checked = date.today() if check_date is None else date.fromisoformat(check_date)
    except (ValueError, TypeError) as error:
        raise ValueError("Укажи даты в формате ГГГГ-ММ-ДД") from error
    if checked < purchased:
        raise ValueError("Дата проверки раньше даты покупки")
    last_day = purchased + timedelta(days=product["warranty_days"] - 1)
    return {"status": "active" if checked <= last_day else "expired", "last_day": last_day.isoformat()}


PRODUCT_ID = {"type": "string", "description": "Артикул, явно указанный клиентом"}
TOOL_FUNCTIONS = {
    "get_product": get_product,
    "get_support_policy": get_support_policy,
    "check_warranty": check_warranty,
}


def call_support_tool(name, arguments):
    return TOOL_FUNCTIONS[name](**arguments)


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
        "purchase_date": {"type": "string", "description": "Дата покупки ГГГГ-ММ-ДД. Пропусти поле, если дата неизвестна."},
        "check_date": {"type": "string", "description": "Дата проверки ГГГГ-ММ-ДД. Пропусти поле для проверки на сегодня."},
    }, ["product_id"]),
]
