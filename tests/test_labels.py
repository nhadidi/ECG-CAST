import unittest

import numpy as np

from ecg_cast.labels import (
    FINDINGS,
    REPORT_FIELDS,
    STATES,
    extract_report_fields,
    parse_statement,
    targets_and_observed,
    training_targets,
)


COLUMN = {finding.name: index for index, finding in enumerate(FINDINGS)}


def reports(*rows):
    return [list(fields) + [""] * (len(REPORT_FIELDS) - len(fields)) for fields in rows]


class MachineReportLabels(unittest.TestCase):
    def mentions(self, text):
        result, _ = parse_statement(text)
        return {(FINDINGS[index].name, state) for index, state in result}

    def test_normalization_and_clause_local_context(self):
        self.assertEqual(self.mentions("Ｓｕｍｍａｒｙ: SINUS   RHYTHM.*"), {
            ("sinus_rhythm", "affirmed"),
        })
        self.assertEqual(self.mentions("No evidence of AFIB with sinus rhythm"), {
            ("atrial_fibrillation", "explicit_negative"),
            ("sinus_rhythm", "affirmed"),
        })
        self.assertEqual(self.mentions("Atrial fibrillation not seen"), {
            ("atrial_fibrillation", "explicit_negative"),
        })
        self.assertEqual(self.mentions("ST-T changes may be due to ischemia"), {
            ("nonspecific_st_t_abnormality", "affirmed"),
            ("ischemia_pattern", "uncertain"),
        })

    def test_comparison_is_field_wide_but_never_crosses_fields(self):
        states, _, _ = extract_report_fields(reports(
            ("atrial fibrillation no longer present and sinus rhythm",),
            ("atrial fibrillation no longer present", "sinus rhythm"),
        ))
        np.testing.assert_array_equal(states[:, COLUMN["atrial_fibrillation"]], [3, 3])
        np.testing.assert_array_equal(states[:, COLUMN["sinus_rhythm"]], [3, 1])

    def test_target_exclusions_and_vt_consolidation(self):
        self.assertEqual(self.mentions("Incomplete right bundle branch block"), {
            ("incomplete_right_bundle_branch_block", "affirmed"),
        })
        self.assertEqual(self.mentions("Nonsustained ventricular tachycardia"), {
            ("ventricular_tachycardia", "affirmed"),
        })
        self.assertNotIn("nonsustained_ventricular_tachycardia", COLUMN)

    def test_differential_and_unresolved_patterns(self):
        self.assertEqual(self.mentions("Sinus rhythm or ectopic atrial rhythm"), {
            ("sinus_rhythm", "uncertain"),
            ("ectopic_atrial_rhythm", "uncertain"),
        })
        self.assertEqual(self.mentions("Sinus rhythm or ectopic atrial rhythm; sinus rhythm"), {
            ("sinus_rhythm", "uncertain"),
            ("sinus_rhythm", "affirmed"),
            ("ectopic_atrial_rhythm", "uncertain"),
        })
        self.assertEqual(self.mentions("Indeterminate QRS axis"), {
            ("left_axis_deviation", "uncertain"),
            ("right_axis_deviation", "uncertain"),
            ("extreme_axis_deviation", "uncertain"),
        })
        self.assertEqual(self.mentions("No indeterminate QRS axis"), set())
        states, _, flags = extract_report_fields(reports(("Regular supraventricular rhythm",)))
        self.assertTrue(flags["regular_supraventricular_rhythm_unspecified"][0])
        self.assertEqual(states[0, COLUMN["supraventricular_tachycardia"]], STATES["uncertain"])

    def test_state_resolution_and_training_mask(self):
        states, present, _ = extract_report_fields(reports(
            ("Atrial fibrillation", "Atrial fibrillation not seen"),
            ("AFIB", "Possible atrial fibrillation"),
            ("AFIB?",),
            ("AFIB no longer present",),
            ("AFIB not seen",),
            ("No AFIB", "Cannot exclude AFIB"),
            ("Sinus rhythm",),
            (),
        ))
        af = COLUMN["atrial_fibrillation"]
        np.testing.assert_array_equal(states[:, af], [4, 1, 2, 3, 0, 2, -1, -1])
        self.assertEqual(states.dtype, np.int8)
        np.testing.assert_array_equal(present, [True] * 7 + [False])
        targets, observed = targets_and_observed(states)
        np.testing.assert_array_equal(targets[:, af], [0, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(observed[:, af], [False, True, False, False, True, False, True, True])
        self.assertEqual(targets.dtype, np.float32)
        self.assertEqual(observed.dtype, np.bool_)

    def test_vocabulary_selection_uses_affirmed_training_ecgs(self):
        states, _, _ = extract_report_fields(reports(
            ("Sinus rhythm", "Normal ECG"),
            ("Possible atrial fibrillation",),
            ("Atrial fibrillation",),
        ))
        self.assertEqual(sum(rule.role == "current_finding" for rule in FINDINGS), 94)
        self.assertEqual(sum(rule.role == "global_summary" for rule in FINDINGS), 3)
        retained = training_targets(states, np.array([0, 1]))
        self.assertEqual([FINDINGS[index].name for index in retained], ["sinus_rhythm"])


if __name__ == "__main__":
    unittest.main()
