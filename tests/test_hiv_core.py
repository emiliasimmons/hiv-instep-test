import sciris as sc
from hiv_core import sim_pars, setup_sim, RandomScreening, CascadeTracker, ExposureTracker


@sc.timer()
def test_sim_builds_and_runs():
    """sim_pars + setup_sim produces a sim that initializes and steps."""
    pars = sim_pars(sim=dict(n_agents=500, dur=1))
    sim = setup_sim(pars)
    sim.run()

    assert 'hiv' in sim.diseases
    assert 'ng' in sim.diseases
    assert 'ct' in sim.diseases
    assert 'syph' in sim.diseases
    assert 'tv' in sim.diseases

    intv_names = [i.name for i in sim.interventions.values()]
    assert 'prep' in intv_names
    assert 'hiv_test' in intv_names
    assert 'ng_tx' in intv_names

    analyzer_names = [a.name for a in sim.analyzers.values()]
    assert 'diagnosis_tracker' in analyzer_names
    assert 'infection_tracker' in analyzer_names

    assert len(sim.connectors) == 4


@sc.timer()
def test_sim_pars_merge():
    """kwargs deep-merge correctly into named groups."""
    pars = sim_pars(sim=dict(n_agents=200), hiv=dict(init_prev=0.10))
    assert pars.sim.n_agents == 200
    assert pars.hiv.init_prev == 0.10
    assert pars.sim.start == 1990
    assert pars.hiv.beta_m2f == 0.035


@sc.timer()
def test_both_testing_interventions_present():
    """Both syndromic testing and random screening are always configured."""
    pars = sim_pars(sim=dict(n_agents=500, dur=1))
    sim = setup_sim(pars)
    sim.init()

    intv_names = [i.name for i in sim.interventions.values()]
    assert 'syndromic_testing' in intv_names
    assert 'random_screening' in intv_names


@sc.timer()
def test_syndromic_arm_disables_screening():
    """Setting screening_rate=0 makes RandomScreening a no-op."""
    pars = sim_pars(screening=dict(screening_rate=0), sim=dict(n_agents=500, dur=1))
    sim = setup_sim(pars)
    sim.init()

    screening = sim.interventions.random_screening
    assert isinstance(screening, RandomScreening)
    assert screening.pars.screening_rate == 0


@sc.timer()
def test_cascade_tracker_present():
    """CascadeTracker is wired into setup_sim and collects data."""
    pars = sim_pars(sim=dict(n_agents=500, dur=1))
    sim = setup_sim(pars)
    sim.run()

    analyzer_names = [a.name for a in sim.analyzers.values()]
    assert 'cascade_tracker' in analyzer_names

    ct = sim.analyzers.cascade_tracker
    assert hasattr(ct, '_data')
    for dname in ('ng', 'ct', 'syph', 'tv', 'hiv'):
        assert dname in ct._data
        for key in ('infected', 'symptomatic', 'new_infections', 'new_symptomatic',
                    'new_care_seekers', 'dx_total', 'dx_screening',
                    'false_neg_total', 'screening_false_neg', 'treated', 'cured'):
            assert key in ct._data[dname], f'Missing {key} in {dname}'


@sc.timer()
def test_exposure_tracker_present():
    """ExposureTracker is wired into setup_sim and collects data."""
    pars = sim_pars(sim=dict(n_agents=500, dur=1))
    sim = setup_sim(pars)
    sim.run()

    analyzer_names = [a.name for a in sim.analyzers.values()]
    assert 'exposure_tracker' in analyzer_names

    et = sim.analyzers.exposure_tracker
    assert hasattr(et, 'sti_exposures')
    assert hasattr(et, 'hiv_exposures')
    assert 'new_sti_exposures' in et.results
    assert 'new_hiv_exposures' in et.results


@sc.timer()
def test_infection_log_present():
    """ss.infection_log() is wired into setup_sim."""
    pars = sim_pars(sim=dict(n_agents=500, dur=1))
    sim = setup_sim(pars)
    sim.run()

    analyzer_names = [a.name for a in sim.analyzers.values()]
    assert 'infection_log' in analyzer_names


@sc.timer()
def test_random_screening_result_separation():
    """RandomScreening records per-disease result keys."""
    pars = sim_pars(sim=dict(n_agents=500, dur=1), screening=dict(screening_rate=0.5))
    sim = setup_sim(pars)
    sim.run()

    screening = sim.interventions.random_screening
    for dname in ('ng', 'ct', 'syph', 'tv'):
        for outcome in ('true_pos', 'false_pos', 'true_neg', 'false_neg'):
            key = f'screened_{outcome}_{dname}'
            assert key in screening.results, f'Missing result key: {key}'


if __name__ == '__main__':
    test_sim_builds_and_runs()
    test_sim_pars_merge()
    test_both_testing_interventions_present()
    test_syndromic_arm_disables_screening()
    test_cascade_tracker_present()
    test_exposure_tracker_present()
    test_infection_log_present()
    test_random_screening_result_separation()
