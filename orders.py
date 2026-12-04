"""第一课的模拟订单工具。每次启动从样本加载，修改只在内存中生效。"""
import json
from pathlib import Path


class OrderStore:
    def __init__(self, orders=None):
        if orders is None:
            sample = Path(__file__).with_name("orders.json")
            orders = json.loads(sample.read_text(encoding="utf-8"))
        self._orders = {order_id: order.copy() for order_id, order in orders.items()}
        self.writes = []

    def get_order(self, order_id):
        if order_id not in self._orders:
            raise ValueError("找不到订单")
        return self._orders[order_id].copy()

    def change_address(self, order_id, new_address):
        order = self.get_order(order_id)
        if order["status"] != "待发货":
            raise ValueError("订单已发货，无法改址")
        if not new_address.strip():
            raise ValueError("请提供新地址")
        new_address = new_address.strip()
        self._orders[order_id]["address"] = new_address
        self.writes.append((order_id, new_address))


def handle_request(store, order_id, new_address, confirmed=False):
    """人工标记确认状态，演示预期流程。下一课才接入中文对话。"""
    order = store.get_order(order_id)
    if order["status"] != "待发货":
        return "订单已发货，无法改址"
    if not confirmed:
        return f"可以修改。确认把 {order_id} 的收货地址改为 {new_address} 吗？"
    store.change_address(order_id, new_address)
    return f"{order_id} 的收货地址已改为 {new_address}"


if __name__ == "__main__":
    store = OrderStore()
    for confirmed in (False, True):
        print(handle_request(store, "A101", "海棠路 8 号", confirmed))
        print("当前地址", store.get_order("A101")["address"], "累计写入次数", len(store.writes))
