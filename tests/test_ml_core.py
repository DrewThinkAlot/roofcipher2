import pandas as pd

from ml.build_dallas_leads import compute_lead_score
from ml.common import make_property_id, normalize_address
from ml.features import ROOF_FEATURE_COLUMNS, TEXT_COMBINED_COL, prepare_roof_features
from ml.property_roof_risk import compute_risk_components


def test_normalize_address_simplifies_tokens() -> None:
    assert normalize_address("123 North Main Street") == "123 NORTH MAIN ST"


def test_normalize_address_drops_unit() -> None:
    assert normalize_address("123 Main St Ste 200") == "123 MAIN ST"


def test_make_property_id_uses_zip() -> None:
    pid = make_property_id("123 Main St", "75201")
    assert pid == "123 MAIN ST|75201"


def test_compute_risk_components_combines_signals() -> None:
    age_comp, conf_comp, vol_comp, total = compute_risk_components(15, 0.8, 2)
    assert round(age_comp, 2) == 0.25
    assert round(conf_comp, 2) == 0.58
    assert vol_comp == 0.15
    assert round(total, 2) == 0.98


def test_compute_lead_score_blends_components() -> None:
    row = pd.Series({"roof_risk_score": 0.8, "expected_roof_job_value": 200000, "area_rank": 1})
    score = compute_lead_score(row)
    assert 70 <= score <= 90


def test_prepare_roof_features_shapes_columns() -> None:
    df = pd.DataFrame(
        {
            "work_description": ["roof replacement"],
            "contractor_name": ["ABC Roofing"],
            "valuation": [150000],
            "square_feet": [5000],
        }
    )
    features = prepare_roof_features(df)
    assert list(features.columns) == ROOF_FEATURE_COLUMNS
    assert features[TEXT_COMBINED_COL].iloc[0].startswith("roof replacement ABC")
    assert not features["valuation"].isna().any()
    assert not features["square_feet"].isna().any()
