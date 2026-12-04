import unittest
from orders import OrderStore, handle_request


class AddressChangeTests(unittest.TestCase):
    def setUp(self):
        self.store = OrderStore({
            "A101": {"status": "待发货", "address": "梧桐路 1 号"},
            "A102": {"status": "已发货", "address": "梧桐路 1 号"},
        })
        self.new_address = "海棠路 8 号"

    def test_inquiry_keeps_original_address(self):
        reply = handle_request(self.store, "A101", self.new_address)
        self.assertIn("确认", reply)
        self.assertEqual(self.store.get_order("A101")["address"], "梧桐路 1 号")
        self.assertEqual(self.store.writes, [])

    def test_confirmation_writes_once(self):
        reply = handle_request(self.store, "A101", self.new_address, confirmed=True)
        self.assertIn("已改为", reply)
        self.assertEqual(self.store.get_order("A101")["address"], self.new_address)
        self.assertEqual(self.store.writes, [("A101", self.new_address)])

    def test_shipped_order_rejects_change_even_with_confirmation(self):
        reply = handle_request(self.store, "A102", self.new_address, confirmed=True)
        self.assertIn("已发货", reply)
        with self.assertRaisesRegex(ValueError, "已发货"):
            self.store.change_address("A102", self.new_address)
        self.assertEqual(self.store.get_order("A102")["address"], "梧桐路 1 号")
        self.assertEqual(self.store.writes, [])


if __name__ == "__main__":
    unittest.main()
