"""The IF-THEN tables of docs/anfis-mf-constraints describe the ANFIS they were read from."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_mf_constraints.if_then import as_record, build_rule_table, markdown
from zero_shot_rl.analysis.anfis_mf_constraints.metrics import summarize_returns
from zero_shot_rl.analysis.anfis_mf_constraints.study import DOMAINS, Arm
from zero_shot_rl.finetune.anfis_z import write_table6_csv
from zero_shot_rl.latent.anfis import ANFIS


def make_model(membership: str):
    torch.manual_seed(0)
    model = ANFIS(
        sensors=[
            {"name": "torso_height", "num_terms": 3, "membership": membership},
            {"name": "torso_upright", "num_terms": 2, "membership": membership},
        ],
        consequent="first_order",
        normalize_inputs=True,
    )
    x = torch.randn(400, 2) * torch.tensor([0.4, 0.6]) + torch.tensor([1.1, 0.2])
    model.init_from_data(x)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    return model.eval(), x, torch.randn(400, 8)


def rebuild(model, record, x):
    """Model output from the printed rule form alone (firing weights from the model)."""
    with torch.no_grad():
        w = model.firing_weights(x).double().numpy()
    values = x.double().numpy()
    out = np.zeros(len(values))
    for rule in record["rules"]:
        f = rule["intercept"] + (values - np.array(rule["xbar"])) @ np.array(rule["slopes"])
        out += w[:, rule["index"]] * f
    return out


class SummarizeReturnsTest(unittest.TestCase):
    def test_select_skips_step0_when_it_scores_highest(self):
        tasks = DOMAINS["walker"].tasks
        arm = Arm("arm", "arm", "walker", "", (1000, 1010), "ft{seed}")
        with tempfile.TemporaryDirectory() as tmp:
            for seed in arm.seeds:
                run = arm.run_dir(Path(tmp), seed)
                run.mkdir()
                for name, scores in (("table6.csv", {0: 900.0, 10: 450.0, 20: 500.0}), ("baseline_table6.csv", {0: 900.0})):
                    write_table6_csv(run / name, tasks, {t: scores for t in tasks})
            summary = summarize_returns(arm, Path(tmp))
        self.assertEqual((summary["select_step"], summary["select_iqm"]), (20, 500.0))
        self.assertEqual(summary["per_seed_select_iqm"], [500.0, 500.0])


class RuleTableTest(unittest.TestCase):
    def check_rebuilds_model(self, model, table, x):
        with torch.no_grad():
            expected = model(x).double().numpy()[:, 0]
        self.assertLess(float(np.abs(rebuild(model, as_record(table), x) - expected).max()), 1e-5)
        self.assertLess(table.recon_error, 1e-5)
        self.assertAlmostEqual(sum(r.share for r in table.rules), 1.0, places=6)

    def test_constrained_terms_keep_their_names_in_stored_order(self):
        model, x, backward = make_model("constrained_gaussian")
        table = build_rule_table(model, x, backward)
        self.check_rebuilds_model(model, table, x)
        height, upright = table.sensors
        self.assertEqual(height.labels, ("Low", "Mid", "High"))
        self.assertEqual(upright.labels, ("Inverted/Tilted", "Upright"))
        self.assertEqual(table.inverted_sensors, ())
        self.assertTrue((np.diff(height.centers) > 0).all())

    def test_crossed_unconstrained_terms_are_named_by_center_and_flagged(self):
        model, x, backward = make_model("gaussian")
        with torch.no_grad():
            model.memberships[0].centers.copy_(torch.tensor([1.0, -1.0, 0.0]))
            model.memberships[1].centers.copy_(torch.tensor([-1.0, 1.0]))
        table = build_rule_table(model, x, backward)
        self.check_rebuilds_model(model, table, x)
        height, upright = table.sensors
        self.assertEqual(height.labels, ("High", "Low", "Mid"))
        self.assertTrue(height.inverted)
        self.assertFalse(upright.inverted)
        self.assertEqual(table.inverted_sensors, ("torso_height",))
        self.assertIn("†", markdown(table))

    def test_markdown_rows_have_the_header_width(self):
        model, x, backward = make_model("constrained_gaussian")
        lines = markdown(build_rule_table(model, x, backward), top=3).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual({line.count("|") for line in lines}, {lines[0].count("|")})
        self.assertNotIn("<br", "".join(lines))


if __name__ == "__main__":
    unittest.main()
