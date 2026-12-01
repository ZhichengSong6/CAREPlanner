import unittest
from source_clock_barrier import ordered_clock


class ClockBarrier(unittest.TestCase):
    def test_delivered_header_waits_for_clock_without_tolerance(self):
        for rtf in (.5,1.):
            t=[0.]
            now=lambda:int(t[0]*rtf*1e9)
            def sleep(dt):t[0]+=dt
            after,status=ordered_clock(5_000_000,now,lambda:t[0],sleep)
            self.assertEqual(status,'ready')
            self.assertGreaterEqual(after,5_000_000)
            self.assertLess(after-5_000_000,210_000)

    def test_paused_and_rewound_clocks_never_qualify_future(self):
        wall=[0.]
        def sleep(dt):wall[0]+=dt
        at,status=ordered_clock(1,lambda:0,lambda:wall[0],sleep)
        self.assertEqual((at,status),(0,'clock_pending'))
        seq=iter((5,4))
        at,status=ordered_clock(10,lambda:next(seq),lambda:0.,lambda dt:None)
        self.assertEqual((at,status),(4,'clock_rewind'))


if __name__=='__main__':unittest.main()
