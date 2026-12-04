import json
import unittest

from agent import NEW_ADDRESS, ORDER_ID, ORIGINAL_ADDRESS, run_turn
from orders import OrderStore


def tool_call(call_id, order_id, address):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "change_address",
            "arguments": json.dumps({"order_id": order_id, "new_address": address}),
        },
    }


class ApprovalTests(unittest.TestCase):
    def test_approval_is_bound_to_order_and_address_and_can_only_be_used_once(self):
        other_order = "B202"
        store = OrderStore({
            ORDER_ID: {"status": "待发货", "address": ORIGINAL_ADDRESS},
            other_order: {"status": "待发货", "address": ORIGINAL_ADDRESS},
        })
        messages = []
        replies = iter([
            {"role": "assistant", "tool_calls": [
                tool_call("wrong_order", other_order, NEW_ADDRESS),
                tool_call("wrong_address", ORDER_ID, "梅花路 6 号"),
                tool_call("approved", ORDER_ID, NEW_ADDRESS),
                tool_call("duplicate", ORDER_ID, NEW_ADDRESS),
            ]},
            {"role": "assistant", "content": "处理完毕"},
        ])
        run_turn(
            store, messages, lambda _: next(replies), "确认修改。",
            emit=lambda _: None, require_approval=True, approval=(ORDER_ID, NEW_ADDRESS),
        )
        tool_results = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
        self.assertEqual(["ok" in result for result in tool_results], [False, False, True, False])
        self.assertEqual([result.get("code") for result in tool_results],
                         ["approval_mismatch", "approval_mismatch", None, "approval_required"])
        self.assertEqual(store.writes, [(ORDER_ID, NEW_ADDRESS)])
        self.assertEqual(store.get_order(other_order)["address"], ORIGINAL_ADDRESS)
