import unittest

from j5_physical_report import analyze


class MaterialDomainReport(unittest.TestCase):
    def test_state_source_only_uses_stop_and_preserves_a_separate_speed_violation(self):
        cell=dict(link="link4",bin=0,observed_material_lower_m=.012,proved_material_upper_m=.014)
        row=dict(index=2,kind="start",actual_owner_ns=44,raw_control_sha256="x",
                 domain=[dict(link="link4",source="physical_integration",speed_mps=.51,cap_mps=.5,
                              beyond_fault_multiplier=False)],
                 physical=dict(trigger_link_speed_mps={"link4":0.},joint_deceleration=[],
                               physical_rest_confirmed=True,any_post_stop_contact=False),
                 hard_brake=dict(qualified=True,trigger_to_actuator_s=.004),
                 cells=[dict(cell,source="measured_header/owned"),dict(cell,source="signed/signed")])
        model=dict(hard_floor_m=.005,links={"link4":dict(s_m=[.010],r_m=[.025])})
        routes={"16937":{"actual_lookup_bins":{"link4":{"indices":[0,1]}}}}
        result=analyze([row],model,routes)
        self.assertEqual(result["counts"]["confirmed_material"],1)
        self.assertEqual(result["counts"]["outside"],1)
        self.assertEqual(result["counts"]["outside_1p05"],0)
        self.assertEqual(len(result["affected_material_cells"]),1)
        witness=result["worst_material_event"]
        self.assertEqual(witness["same_link_bin_used_by_offline_routes"],["16937"])
        self.assertAlmostEqual(witness["lower_excess_m"],.002)
