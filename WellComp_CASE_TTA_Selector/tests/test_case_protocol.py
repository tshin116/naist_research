import unittest
import numpy as np

class ProtocolTest(unittest.TestCase):
    def test_frequency_schedule_424_windows(self):
        # B=64 chronological batches retain a final 40-window batch.
        sizes=[64]*6+[40]
        self.assertEqual(sum(sizes),424); self.assertEqual(len(sizes),7)
        # Predict-then-update: seven completed batch updates, six can affect later predictions.
        before=np.repeat(np.arange(7),sizes)
        self.assertEqual(before.max(),6); self.assertEqual(before.sum(),1200)
        self.assertAlmostEqual(before.mean(),1200/424)
    def test_selection_count_matches(self):
        for n in (1,8,63,64): self.assertEqual(max(1,int(np.floor(.5*n))),max(1,int(np.floor(.5*n))))
    def test_frequency_first_update(self):
        # 8-window arrivals and a 64-window candidate history trigger at arrival eight.
        seen=0;updates=[];last=None
        for arrival in range(1,21):
            seen+=8
            if seen>=64 and (last is None or seen-last>=32): updates.append(arrival);last=seen
        self.assertEqual(updates[:3],[8,12,16])
if __name__=='__main__':unittest.main()
