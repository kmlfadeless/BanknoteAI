from app.agent.schemas import CriteriaUpdate, SearchCriteria, SideDescription


def test_merge_keeps_old_values_and_collects_sides():
    first = SearchCriteria(countries=["ua"], sides=[SideDescription(claimed_side="obverse", features=["portrait"])])
    update = CriteriaUpdate(denomination="100", sides=[SideDescription(claimed_side="reverse", features=["building"])])
    merged = first.merged(update)
    assert (merged.countries, merged.denomination) == (["ua"], "100")
    assert [s.claimed_side for s in merged.sides] == ["obverse", "reverse"]
    assert merged.merged(update).sides == merged.sides  # no duplicates


def test_specificity_and_missing():
    assert SearchCriteria().specificity() == 0
    detailed = SearchCriteria(countries=["ua"], denomination="100", year_from=2014, year_to=2014,
                              sides=[SideDescription(features=["Shevchenko"], colors=["green"])])
    assert detailed.specificity() >= 4
    assert detailed.missing() == []
    assert SearchCriteria(regions=["europe"]).missing()[0] == "which country of the region"
