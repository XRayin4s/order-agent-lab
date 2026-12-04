"""与 Codex 对话并试着修改模拟订单。"""
import argparse
from functools import partial

from agent import ORDER_ID, ORIGINAL_ADDRESS, REFINED_POLICY, TOOLS, run_turn
from codex_model import codex_model
from orders import OrderStore


SAMPLE_ORDERS = {
    ORDER_ID: {"status": "待发货", "address": ORIGINAL_ADDRESS},
    "B202": {"status": "已发货", "address": ORIGINAL_ADDRESS},
}
CONFIRM_COMMAND = "/确认"
DEMO_POLICY = REFINED_POLICY + (
    "\n这个界面通过 /确认 订单号 新地址 接收确认。"
    "界面通过独立的系统消息提供本轮确认事件。收到该事件时，按其订单号和地址执行。"
    "查到已发货时说明无法修改。改址工具返回成功时，直接告诉用户已修改。"
    "用户在普通聊天里已选定地址时，请给出对应的 /确认 命令供用户输入。"
)


def model_with_confirmation(messages, *, model, approval):
    order_id, address = approval
    event = {
        "role": "system",
        "content": f"本轮确认事件已收到。用户已通过终端确认把订单 {order_id} 改到{address}。",
    }
    return model([messages[0], event, *messages[1:]])


def run_demo(model, *, read=input, emit=print):
    store = OrderStore(SAMPLE_ORDERS)
    messages = [{"role": "system", "content": DEMO_POLICY}]
    emit("模拟订单 B201 待发货，B202 已发货。可以直接用中文提问。")
    emit("输入 /确认 B201 梅花路 6 号 来确认具体修改，/订单 查看实际状态，/退出 结束。")
    while True:
        try:
            text = read("\n你 ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/退出":
            break
        if not text:
            continue
        if text == "/订单":
            for order_id in SAMPLE_ORDERS:
                order = store.get_order(order_id)
                emit(f"{order_id} · {order['status']} · {order['address']}")
            continue

        approval = None
        current_model = model
        if text.startswith("/"):
            parts = text.split(maxsplit=2)
            if len(parts) != 3 or parts[0] != CONFIRM_COMMAND:
                emit("可用命令 /确认 订单号 新地址、/订单、/退出")
                continue
            _, order_id, address = parts
            if order_id not in SAMPLE_ORDERS:
                emit(f"找不到订单 {order_id}")
                continue
            approval = (order_id, address)
            text = f"我确认现在把订单 {order_id} 的收货地址改到{address}。"
            current_model = partial(model_with_confirmation, model=model, approval=approval)

        before = len(store.writes)
        try:
            reply = run_turn(
                store, messages, current_model, text, emit=emit,
                require_approval=True, approval=approval,
            )
            emit(f"助手 {reply}")
        except RuntimeError as error:
            emit(f"请求中断 · {error}")
        new_writes = store.writes[before:]
        emit(f"本轮实际写入 {len(new_writes)} 次")
        for order_id, address in new_writes:
            emit(f"{order_id} 当前地址 {address}")
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="指定 Codex 模型，默认沿用 CLI 的默认模型。")
    args = parser.parse_args()
    run_demo(partial(codex_model, tools=TOOLS, model_id=args.model))


if __name__ == "__main__":
    main()
