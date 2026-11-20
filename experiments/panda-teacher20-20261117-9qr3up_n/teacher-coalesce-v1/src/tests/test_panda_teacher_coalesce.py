import copy,unittest
from panda_teacher_coalesce import coalesce_seed13

def script_fixture():
    rows=[dict(kind='contact',requests=[dict(op='hold')],label='secure_hold')]
    for step in (10225,10325,10425,10525,10625):
        action=[0.]*24;action[16]=step*.00001
        rows.append(dict(kind='move',action_type='qpos',action=action,holding=[],support_arms=[0,1,2],label=f'top_transfer:{step}'))
    rows.append(dict(kind='contact',requests=[dict(op='begin_release')],label='release_2_0'))
    return rows

class CoalesceTests(unittest.TestCase):
    def test_exactly_one_internal_target_removed_all_other_fields_unchanged(self):
        before=script_fixture();saved=copy.deepcopy(before);after,proof=coalesce_seed13(before,2026111713)
        self.assertEqual(after,before[:3]+before[4:]);self.assertEqual(before,saved)
        self.assertEqual(proof['removed_candidate'],before[3])
    def test_wrong_seed_missing_duplicate_or_nonadjacent_boundary_rejected(self):
        with self.assertRaises(ValueError):coalesce_seed13(script_fixture(),2026111712)
        for mutate in (lambda s:s.pop(3),lambda s:s.insert(3,copy.deepcopy(s[3])),
                       lambda s:s[2].update(label='top_transfer:999'),lambda s:s[4].update(action_type='ee')):
            rows=script_fixture();mutate(rows)
            with self.assertRaises(ValueError):coalesce_seed13(rows,2026111713)
    def test_cannot_remove_companion_gripper_contact_or_support_change(self):
        for mutate in (lambda s:s[3]['action'].__setitem__(0,.1),lambda s:s[3]['action'].__setitem__(23,.1),
                       lambda s:s[3].update(holding=[{'arm':'arm_2'}]),lambda s:s[3].update(support_arms=[]),
                       lambda s:s[3].update(kind='contact')):
            rows=script_fixture();mutate(rows)
            with self.assertRaises(ValueError):coalesce_seed13(rows,2026111713)

if __name__=='__main__':unittest.main()
