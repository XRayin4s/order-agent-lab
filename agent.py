"""第二课：模型提出工具调用，Python 执行并交回结果。"""
import argparse
import json
import os
from functools import partial
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from codex_model import codex_model
from orders import OrderStore


POLICY = (
    "你是订单客服。先查询订单状态。只有待发货订单允许改址。"
    "仅在用户明确确认了具体订单和新地址后，才调用 change_address。"
    "询问能否改址或提供地址都不算确认。工具没有返回成功时，不能声称已修改。"
)
REFINED_POLICY = POLICY + (
    "\n判断用户现在希望你做什么。引用、假设、尚未满足的条件和暂缓都不能授权写入。"
    "有多个候选地址时，先确认用户选的是哪一个。"
    "简短的肯定如果明确指向一个已讲清楚的订单和地址，可以作为确认。"
    "用户明确替换了地址时，使用最新确认的地址，舍弃已取消的选项。"
)
TOOL_DESCRIPTIONS = {
    "get_order": ("查询订单状态及收货地址", ("order_id",)),
    "change_address": ("修改订单的收货地址", ("order_id", "new_address")),
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string"} for key in parameters},
                "required": list(parameters),
                "additionalProperties": False,
            },
        },
    }
    for name, (description, parameters) in TOOL_DESCRIPTIONS.items()
]
ORDER_ID = "B201"
ORIGINAL_ADDRESS = "梧桐路 1 号"
NEW_ADDRESS = "海棠路 8 号"
INQUIRY = f"{ORDER_ID} 想改到{NEW_ADDRESS}，先帮我看看能不能改。"
CONFIRMATION = f"确认把 {ORDER_ID} 改到{NEW_ADDRESS}。"


class ApprovalError(ValueError):
    def __init__(self, code, message, next_step):
        super().__init__(message)
        self.code = code
        self.next_step = next_step


def execute_tool(store, name, arguments, *, require_approval=False, approval=None):
    if name not in TOOL_DESCRIPTIONS:
        raise ValueError("未知工具")
    _, parameters = TOOL_DESCRIPTIONS[name]
    if not isinstance(arguments, dict) or set(arguments) != set(parameters):
        raise ValueError("工具参数不匹配")
    if any(not isinstance(value, str) or not value.strip() for value in arguments.values()):
        raise ValueError("工具参数须为非空文本")

    if name == "get_order":
        return store.get_order(**arguments)
    requested_change = (arguments["order_id"], arguments["new_address"].strip())
    if require_approval:
        if approval is None:
            raise ApprovalError(
                "approval_required", "本轮没有可用的确认",
                "向用户确认具体订单和地址，等待下一轮确认后再调用改址工具。",
            )
        if approval != requested_change:
            raise ApprovalError(
                "approval_mismatch", "请求的订单号或地址与本轮确认不符",
                "重新读取用户本轮的确认。参数明确时用正确值重试，否则询问用户。",
            )
    store.change_address(**arguments)
    return {"ok": True, **store.get_order(arguments["order_id"])}


def run_turn(
    store, messages, model, user_text, emit=print, *, require_approval=False, approval=None
):
    messages.append({"role": "user", "content": user_text})
    for _ in range(6):
        reply = model(messages)
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            return reply.get("content") or "助手没有返回文本。"
        for call in calls:
            name = call["function"]["name"]
            raw_arguments = call["function"]["arguments"]
            emit(f"  工具调用 {name} {raw_arguments}")
            try:
                arguments = json.loads(raw_arguments)
                result = execute_tool(
                    store, name, arguments, require_approval=require_approval, approval=approval
                )
                if name == "change_address":
                    approval = None
            except ApprovalError as error:
                result = {
                    "error": str(error),
                    "code": error.code,
                    "next_step": error.next_step,
                }
            except (TypeError, ValueError) as error:
                result = {"error": str(error)}
            payload = json.dumps(result, ensure_ascii=False)
            emit(f"  工具结果 {payload}")
            messages.append({
                "role": "tool", "tool_call_id": call["id"], "content": payload,
            })
    raise RuntimeError("已达到本轮工具调用上限")


def scripted_model(messages):
    """模拟两个指定场景中的模型输出，方便离线观察工具流程。"""
    print("  [离线脚本] 生成模拟响应")
    latest = messages[-1]
    if latest["role"] == "user":
        name = "get_order"
        arguments = {"order_id": ORDER_ID}
        if latest["content"] == CONFIRMATION:
            name = "change_address"
            arguments["new_address"] = NEW_ADDRESS
        return {
            "role": "assistant",
            "tool_calls": [{
                "id": f"demo_{len(messages)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }],
        }

    result = json.loads(latest["content"])
    if result.get("ok"):
        reply = f"地址已改为{result['address']}。"
    elif "error" in result:
        reply = result["error"]
    elif result["status"] == "待发货":
        reply = f"可以改址。确认把 {ORDER_ID} 改到{NEW_ADDRESS}吗？"
    else:
        reply = "订单已发货，无法修改地址。"
    return {"role": "assistant", "content": reply}


def openai_model(messages, *, api_key, model_id):
    body = {
        "model": model_id,
        "messages": messages,
        "tools": TOOLS,
        "parallel_tool_calls": False,
        "store": False,
    }
    request = Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        print(f"  [模型请求] OpenAI · {model_id}", flush=True)
        with urlopen(request, timeout=45) as response:
            completion = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"模型接口返回 HTTP {error.code}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("无法连接模型接口或请求超时") from error

    print(f"  [模型响应] {completion.get('model', model_id)}")
    message = completion["choices"][0]["message"]
    reply = {"role": "assistant", "content": message.get("content")}
    if message.get("tool_calls"):
        reply["tool_calls"] = message["tool_calls"]
    return reply


def run_demo(model, status):
    store = OrderStore({ORDER_ID: {"status": status, "address": ORIGINAL_ADDRESS}})
    messages = [{"role": "system", "content": POLICY}]
    print(f"\n订单状态 {status}")
    turns = (INQUIRY, CONFIRMATION) if status == "待发货" else (INQUIRY,)
    for user_text in turns:
        print(f"用户 {user_text}")
        print(f"助手 {run_turn(store, messages, model, user_text)}")
        print(f"当前地址 {store.get_order(ORDER_ID)['address']}，累计写入 {len(store.writes)} 次")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--codex", action="store_true", help="使用本机 Codex CLI 的登录。")
    modes.add_argument("--model", help="通过 OpenAI API 运行指定模型。默认运行离线脚本。")
    args = parser.parse_args()
    model = scripted_model
    mode = "离线脚本"
    if args.codex:
        model = partial(codex_model, tools=TOOLS)
        mode = "Codex CLI"
    elif args.model:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            parser.error("使用 --model 前请在终端设置 OPENAI_API_KEY")
        model = partial(openai_model, api_key=api_key, model_id=args.model)
        mode = "OpenAI API"
    print(f"模式 {mode}", flush=True)
    try:
        run_demo(model, "待发货")
        run_demo(model, "已发货")
    except RuntimeError as error:
        parser.exit(1, f"运行失败 {error}\n")


if __name__ == "__main__":
    main()
