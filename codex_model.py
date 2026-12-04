"""Adapt Codex CLI responses to the order agent's tool-call loop."""
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import getproxies


def codex_model(messages, *, tools, model_id=None, trace=True):
    tool_names = [tool["function"]["name"] for tool in tools]
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["reply", *tool_names]},
            "order_id": {"type": ["string", "null"]},
            "new_address": {"type": ["string", "null"]},
            "reply": {"type": ["string", "null"]},
        },
        "required": ["action", "order_id", "new_address", "reply"],
        "additionalProperties": False,
    }
    prompt = (
        "你是模拟订单客服。根据对话历史和工具结果，返回下一步动作。"
        "只输出符合 schema 的 JSON。需要操作订单时，填写工具名称和所需参数。"
        "要回复用户时，action 填 reply，reply 填中文回复。"
        "未使用的字段填 null。订单工具由外部 Python 程序执行。"
        "不使用终端、文件或你自己的工具。\n"
        + json.dumps({"tools": tools, "messages": messages}, ensure_ascii=False)
    )
    environment = os.environ.copy()
    proxy = getproxies().get("https")
    if proxy:
        environment.setdefault("HTTPS_PROXY", proxy)

    with TemporaryDirectory(prefix="order-agent-") as directory:
        schema_path = Path(directory) / "schema.json"
        answer_path = Path(directory) / "answer.json"
        schema_path.write_text(json.dumps(schema, ensure_ascii=False), encoding="utf-8")
        command = [
            "codex", "exec", "--ignore-user-config", "--ephemeral",
            "--sandbox", "read-only", "--skip-git-repo-check",
            "--output-schema", str(schema_path), "-o", str(answer_path),
        ]
        if model_id:
            command.extend(["--model", model_id])
        command.append("-")
        if trace:
            print("  [模型请求] Codex CLI", flush=True)
        try:
            run = subprocess.run(
                command, cwd=directory, input=prompt, encoding="utf-8",
                capture_output=True, env=environment, timeout=60,
            )
        except FileNotFoundError as error:
            raise RuntimeError("终端找不到 codex 命令") from error
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("等待 Codex 模型响应超时") from error
        if run.returncode:
            raise RuntimeError(f"Codex CLI 请求失败（退出码 {run.returncode}）")
        try:
            answer = json.loads(answer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RuntimeError("Codex 没有返回有效的 JSON 响应") from error

    if trace:
        print(f"  [模型响应] Codex 选择 {answer['action']}")
    if answer["action"] == "reply":
        return {"role": "assistant", "content": answer["reply"]}

    tool = next(tool for tool in tools if tool["function"]["name"] == answer["action"])
    required = tool["function"]["parameters"]["required"]
    arguments = {name: answer[name] for name in required}
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": f"codex_{len(messages)}",
            "type": "function",
            "function": {
                "name": answer["action"],
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        }],
    }
