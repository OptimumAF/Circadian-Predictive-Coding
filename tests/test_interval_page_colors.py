"""Keep the alternate interval band on the native PDF and SVG paths."""

from importlib.util import find_spec
from unittest import skipUnless
from xml.etree import ElementTree


@skipUnless(find_spec("reportlab") is not None, "optional historical graphics dependency")
def test_second_pair_interval_bands_serialize_in_both_formats() -> None:
    from reportlab.graphics.shapes import Rect
    from reportlab.lib.colors import HexColor

    from scripts.export_development_ledger import _encode_pages
    from scripts.interval_pages import draw_pages

    def metric(estimated: bool) -> dict:
        return {
            "primary_endpoint": True,
            "metric": "final_mean_task_accuracy" if estimated else "signed_forgetting_a",
            "preferred_direction": "higher" if estimated else "lower",
            "summary": {
                "observations": [{"seed": 1}, {"seed": 2}],
                "planned_seed_count": 2,
                "observed_seed_count": 2,
                "mean": 0.0,
                "observed_sample_standard_deviation": 0.1 if estimated else 0.0,
                "standard_error": 0.07 if estimated else 0.0,
                "marginal_interval": {"lower": -0.2, "upper": 0.2} if estimated else None,
                "simultaneous_interval": {"lower": -0.4, "upper": 0.4} if estimated else None,
                "interval_status": "estimated" if estimated else "zero_observed_variance",
            },
        }

    view = {
        "families": [
            {
                "name": "Synthetic family",
                "contrasts": [
                    {"left": arm, "right": "control", "metrics": [metric(True), metric(False)]}
                    for arm in ("first", "second")
                ],
            }
        ],
        "coverage": {
            "available_simultaneous_primary_intervals": 2,
            "primary_contrast_statements": 4,
            "cells": 6,
            "metric_vectors": 12,
            "seed_observations": 24,
            "negative_seed_observations": 0,
            "null_seed_observations": 0,
        },
        "analysis_contract": {
            "marginal_critical": 2.0,
            "simultaneous_critical": 4.0,
            "family_alpha": 0.05,
            "zero_deviation_tolerance": 0.0,
        },
        "replication": {"distinct_source_seeds": 2},
    }

    (page,) = draw_pages(view)
    limit = 1024**2
    pdf, (svg,) = _encode_pages([page], page_count=1, limit=limit)
    assert 0 < len(pdf) <= limit and pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert 0 < len(svg) <= limit
    root = ElementTree.fromstring(svg)
    assert root.tag.rsplit("}", 1)[-1] == "svg"
    text = [part.strip() for part in root.itertext()]
    assert text.count("estimated") == text.count("zero_observed_variance") == 2

    # The alternate simultaneous-interval fill first appears on row three.
    fills = [
        shape.fillColor
        for shape in page.contents
        if isinstance(shape, Rect) and shape.x == 1969 and shape.width == 366
    ]
    assert fills == [HexColor("#E6F3F0")] * 2 + [HexColor("#F4FAF9")] * 2
