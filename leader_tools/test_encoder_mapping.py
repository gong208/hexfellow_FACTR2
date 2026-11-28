import unittest
from preview_leader import ContinuousEncoderMapping


class EncoderMappingTests(unittest.TestCase):
    def mapper(self, baseline=None):
        return ContinuousEncoderMapping(dict(reference_joint_deg=[90,90,90,0,0,0,0],
            signs=[1,1,-1,1,-1,-1,1], counts_per_turn=4096),
            baseline or [-550,1536,4028,1021,36,1914,5082])

    def test_reported_failure_corrects_turn_without_resetting_zero(self):
        mapping = self.mapper()
        q = mapping.update([-615,1528,4162,1005,20,1871,882])
        self.assertAlmostEqual(q[6], -9.140625)
        self.assertAlmostEqual(q[2], 78.22265625)
        self.assertEqual(mapping.unwrapped[-1], 4978)

    def test_whole_turn_changes_leave_reference_pose_unchanged(self):
        mapping = self.mapper()
        counts = [v+4096*k for v,k in zip(mapping.baseline,[1,-2,3,-1,1,0,-1])]
        self.assertEqual(mapping.update(counts), [90,90,90,0,0,0,0])

    def test_encoder_wrap_is_continuous_in_both_directions(self):
        mapping = self.mapper([4090]*7)
        q0 = mapping.update([4090]*7)
        q1 = mapping.update([5]*7)
        self.assertAlmostEqual(q1[0]-q0[0], 11*360/4096)
        q2 = mapping.update([4090]*7)
        self.assertEqual(q2, q0)

    def test_motion_past_half_turn_does_not_jump_back(self):
        mapping = self.mapper([1]*7)
        for value in (1,1001,2001,3001,4001,5001):
            q = mapping.update([value]*7)
        self.assertAlmostEqual(q[0], 90+5000*360/4096)


if __name__ == '__main__':
    unittest.main()
