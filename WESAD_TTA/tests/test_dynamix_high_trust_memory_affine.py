import unittest

from TTA.adapt_algorithm.dynamix_high_trust_memory_affine import high_trust_batch_weight


class HighTrustBatchWeightTest(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(high_trust_batch_weight(0.0), 0.0)
        self.assertAlmostEqual(high_trust_batch_weight(1.0), 0.95)

    def test_low_gate_stays_close_to_original_dynamix(self):
        gate = 0.1
        original = 0.3 * gate
        high_trust = high_trust_batch_weight(gate)
        self.assertGreater(high_trust, original)
        self.assertLess(high_trust - original, 0.0001)

    def test_high_gate_can_exceed_thirty_percent(self):
        self.assertGreater(high_trust_batch_weight(0.8), 0.5)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            high_trust_batch_weight(0.5, base_max=0.8, ceiling=0.5)


if __name__ == "__main__":
    unittest.main()
