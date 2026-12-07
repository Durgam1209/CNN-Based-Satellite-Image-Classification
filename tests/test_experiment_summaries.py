import unittest

from src import compare_training_strategies as experiments


class ExperimentSummaryTests(unittest.TestCase):
    def setUp(self):
        self.results = []
        for configuration_index, (strategy, augmentation) in enumerate(
            experiments.RUNS
        ):
            for seed_index, seed in enumerate(experiments.SEEDS):
                self.results.append({
                    "experiment": experiments.experiment_id(
                        strategy[0], augmentation[0], seed
                    ),
                    "seed": seed,
                    "training_strategy": strategy[1],
                    "augmentation": augmentation[1],
                    "test_accuracy": 0.80 + seed_index * 0.01,
                    "test_macro_f1": (
                        0.70
                        + configuration_index * 0.01
                        + seed_index * 0.005
                    ),
                    "best_validation_loss": 1.0 - configuration_index * 0.01,
                    "training_time_seconds": (
                        120 + configuration_index * 10 + seed_index * 3
                    ),
                    "trainable_parameters": {
                        "E1": 100,
                        "E2": 200,
                        "E3": 300,
                    }[strategy[0]],
                    "total_parameters": 1000,
                })

    def test_summaries_report_mean_and_sample_standard_deviation(self):
        summaries = experiments.summarize_results(self.results)
        baseline = next(
            row for row in summaries if row["configuration"] == "E1_none"
        )

        self.assertEqual(len(summaries), 12)
        self.assertEqual(baseline["seed_count"], 3)
        self.assertAlmostEqual(baseline["test_accuracy_mean_percent"], 81.0)
        self.assertAlmostEqual(
            baseline["test_accuracy_std_percentage_points"], 1.0
        )
        self.assertTrue(all(row["training_time_mean_minutes"] > 0 for row in summaries))

    def test_comparison_identifies_highest_mean_macro_f1(self):
        analysis = experiments.build_comparison_analysis(
            experiments.summarize_results(self.results)
        )

        self.assertEqual(
            analysis["best_macro_f1_configuration"]["configuration"],
            "E3_combined",
        )
        self.assertEqual(
            analysis["repetitions_per_configuration"],
            len(experiments.SEEDS),
        )
        self.assertIn("E3_combined", analysis["comparison_rationale"])

    def test_per_class_summary_reports_seed_variation(self):
        rows = [
            {
                "training_strategy": "Frozen feature extractor",
                "augmentation": "No augmentation",
                "class": "forest",
                "seed": seed,
                "precision": value,
                "recall": value,
                "f1": value,
                "support": 10,
            }
            for seed, value in zip(experiments.SEEDS, (0.5, 0.6, 0.7))
        ]

        summary = experiments.summarize_per_class(rows)[0]

        self.assertAlmostEqual(summary["f1_mean"], 0.6)
        self.assertAlmostEqual(summary["f1_std"], 0.1)
        self.assertEqual(summary["support"], 10)


if __name__ == "__main__":
    unittest.main()
