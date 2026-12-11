PRODUCTS = {
    "cable-c100": {
        "name": "Кабель USB-C C100",
        "specs": "Зарядка и передача данных. Видео не поддерживается.",
        "supports_video": False,
    },
    "cable-c200": {
        "name": "Кабель USB-C C200",
        "specs": "Поддерживает видео, если источник и монитор поддерживают DisplayPort Alt Mode по USB-C.",
        "supports_video": True,
    },
    "thermos-t500": {
        "name": "Термос T500",
        "specs": "Объём 500 мл, винтовая крышка с силиконовым уплотнителем.",
    },
}

POLICIES = {
    "delivery": "При задержке попросить номер заказа и передать его оператору для проверки статуса.",
    "defect": "При дефекте попросить номер заказа и фото. Решение об обмене принимает оператор после проверки.",
    "compatibility": "Уточнить модели товара и устройства. Проверить характеристики перед подтверждением совместимости.",
}

def get_product(product_id: str) -> dict:
    """Возвращает название и характеристики товара по артикулу."""
    if product_id not in PRODUCTS:
        raise ValueError(f"Товар {product_id} не найден")
    return {"product_id": product_id, **PRODUCTS[product_id]}


def get_support_policy(topic: str) -> dict[str, str]:
    """Возвращает правило поддержки по теме delivery, defect или compatibility."""
    if topic not in POLICIES:
        raise ValueError(f"Для темы {topic} нет правила поддержки")
    return {"topic": topic, "policy": POLICIES[topic]}


def check_video_compatibility(
    product_id: str,
    source_supports_dp: bool | None = None,
    monitor_supports_dp: bool | None = None,
) -> dict[str, str]:
    """Проверяет прямое подключение монитора по USB-C через DisplayPort Alt Mode."""
    for value in (source_supports_dp, monitor_supports_dp):
        if value is not None and not isinstance(value, bool):
            raise ValueError("Поддержка DisplayPort Alt Mode задаётся как true, false или null")
    product = get_product(product_id)
    if "supports_video" not in product:
        raise ValueError(f"Товар {product_id} не является кабелем USB-C")
    if not product["supports_video"]:
        return {"status": "incompatible", "reason": "Кабель не передаёт видео."}
    if source_supports_dp is False or monitor_supports_dp is False:
        return {"status": "incompatible", "reason": "Для этого подключения нужен DisplayPort Alt Mode на обоих устройствах."}
    if source_supports_dp is None or monitor_supports_dp is None:
        return {"status": "unknown", "reason": "Уточните поддержку DisplayPort Alt Mode на источнике и мониторе."}
    return {"status": "compatible", "reason": "Кабель передаёт видео, оба устройства поддерживают DisplayPort Alt Mode."}


PRODUCT_ID = {"type": "string", "description": "Артикул, явно указанный клиентом"}
TOOL_FUNCTIONS = {
    "get_product": get_product,
    "get_support_policy": get_support_policy,
    "check_video_compatibility": check_video_compatibility,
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
    tool_schema("check_video_compatibility", {
        "product_id": PRODUCT_ID,
        "source_supports_dp": {"type": "boolean", "description": "Поддержка Alt Mode у источника. Пропусти поле, если неизвестно."},
        "monitor_supports_dp": {"type": "boolean", "description": "Поддержка Alt Mode у монитора. Пропусти поле, если неизвестно."},
    }, ["product_id"]),
]
