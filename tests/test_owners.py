from retire import agent, decide, owners, recap, review, triage

GROWTH = dict(years_to_retirement=30, accounts="IRA", goal="growth", new_money_here=False)
RETIRED = dict(years_to_retirement=0, accounts="taxable", goal="income", new_money_here=False)


def test_growth_profile_phrases():
    assert owners.portfolio(GROWTH) == "a couple's long-term growth portfolio of stocks, held in IRAs"
    assert owners.portfolio(GROWTH, n_accounts="two", whose="their").endswith("held in two IRAs")
    f = owners.facts(GROWTH)
    assert "about 30 years from retirement" in f and "elsewhere" in f and "no tax" in f
    assert "rebound" in owners.tradeoff(GROWTH)


def test_retired_profile_phrases():
    assert owners.retired(RETIRED) and not owners.tax_free(RETIRED)
    assert "retired" in owners.facts(RETIRED) and "capital-gains tax" in owners.facts(RETIRED)
    assert "large loss" in owners.tradeoff(RETIRED)
    assert owners.portfolio(RETIRED).endswith("held in taxable accounts")


def test_prompts_use_config_profile():
    p = owners.profile()
    for text in (decide.SYSTEM, decide.SYSTEM_V2, agent.SYSTEM_BASE):
        assert owners.facts(p) in text
    assert owners.stage(p) in review.SYSTEM and owners.stage(p) in recap.SYSTEM
    for text in (decide.SYSTEM, decide.SYSTEM_V2, agent.SYSTEM_BASE, review.SYSTEM, recap.SYSTEM, triage.SYSTEM):
        assert "{" not in text.split("REFERENCE")[0] and "Simon" not in text and "Valentina" not in text
