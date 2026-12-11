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
