from retire import agent, decide, learn, owners, recap, review, triage

GROWTH = dict(who="a couple", years_to_retirement=30, accounts="IRA", goal="growth", new_money_here=False)
RETIRED = dict(who="a couple", years_to_retirement=0, accounts="taxable", goal="income", new_money_here=False)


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
    for text in (decide.system_prompt(), agent.base_prompt()):
        assert owners.facts(p) in text
    assert owners.stage(p) in review.system_prompt() and owners.stage(p) in recap.system_prompt()
    prompts = (decide.system_prompt(), agent.base_prompt(), review.system_prompt(), recap.system_prompt(),
               triage.system_prompt(), learn.lesson_system())
    for text in prompts:
        assert "{" not in text.split("REFERENCE")[0] and "Simon" not in text and "Valentina" not in text


def test_prompts_follow_a_different_profile():
    solo = dict(RETIRED, who="an investor")
    assert "an investor understand" in triage.system_prompt(solo)
    assert "an investor's stock alerts" in learn.lesson_system(solo)
    assert "The investor decide" in agent.base_prompt(solo) and "retired" in agent.base_prompt(solo)
    assert "large loss" in decide.system_prompt(solo)
    assert "letter to an investor" in recap.system_prompt(solo)
    assert "couple" not in " ".join([triage.system_prompt(solo), learn.lesson_system(solo), agent.base_prompt(solo),
                                     decide.system_prompt(solo), recap.system_prompt(solo), review.system_prompt(solo)])
