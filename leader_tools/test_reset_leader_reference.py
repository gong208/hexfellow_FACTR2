import json
from pathlib import Path
import tempfile
import unittest

from preview_leader import ContinuousEncoderMapping, load_mapping
from reset_leader_reference import install_reference


class ReferenceResetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root/'mapping.json'
        self.old_reference = dict(side='left', reference_counts=[100]*7)
        (self.root/'old.json').write_text(json.dumps(self.old_reference))
        self.original = dict(side='left', calibrated=False, reference_file='old.json',
            reference_joint_deg=[90,90,90,0,0,0,0], signs=[1,1,-1,1,-1,-1,1],
            counts_per_turn=4096, reference_photo='old-photo.png',
            direction_validation=dict(status='user_verified'))
        self.path.write_text(json.dumps(self.original))
        self.captured = dict(side='left', reference_counts=[300,400,500,600,700,800,900],
                             captured_utc='2026-11-27T00:00:00Z', calibrated=False)

    def test_new_pose_maps_to_existing_angles_and_backup_restores_old_pose(self):
        original_bytes = self.path.read_bytes()
        ref_path, backup = install_reference(self.path, self.captured, 'test')
        config, baseline = load_mapping(self.path)
        self.assertEqual(ContinuousEncoderMapping(config, baseline).update(self.captured['reference_counts']),
                         self.original['reference_joint_deg'])
        self.assertEqual(config['signs'],self.original['signs'])
        self.assertEqual(config['direction_validation'],self.original['direction_validation'])
        self.assertEqual(config['visual_mapping_validation']['status'],'pending_after_reference_reset')
        self.assertNotIn('reference_photo', config)
        self.assertEqual(backup.read_bytes(),original_bytes)
        _, old = load_mapping(backup)
        self.assertEqual(old,[100]*7)
        self.assertEqual(json.loads((self.root/'old.json').read_text()),self.old_reference)

    def test_invalid_capture_preserves_mapping_and_creates_no_backup(self):
        before=self.path.read_bytes()
        self.captured['reference_counts'][2]=float('nan')
        with self.assertRaises(ValueError):
            install_reference(self.path,self.captured,'bad')
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),['mapping.json','old.json'])


if __name__ == '__main__':
    unittest.main()
