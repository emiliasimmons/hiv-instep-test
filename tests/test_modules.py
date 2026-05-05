import numpy as np
import sciris as sc
import starsim as ss
from hiv_core import sim_pars, setup_sim, DiagnosisTracker, RandomScreening, STIDxPrEP


@sc.timer()
def test_random_screening_init():
    """RandomScreening initializes with expected states."""
    pars = sim_pars(sim=dict(n_agents=500, dur=1))
    sim = setup_sim(pars)
    sim.init()

    screening = sim.interventions.random_screening
    assert isinstance(screening, RandomScreening)
    assert hasattr(screening, 'ti_tested')
    assert hasattr(screening, 'ti_referred')
    assert screening.pars.screening_rate > 0


@sc.timer()
def test_diagnosis_tracker_sets_diagnosed():
    """After a short run, the diagnosed state should exist and be populated."""
    pars = sim_pars(sim=dict(n_agents=500, dur=5))
    sim = setup_sim(pars)
    sim.run()

    tracker = sim.analyzers.diagnosis_tracker
    assert isinstance(tracker, DiagnosisTracker)
    assert hasattr(tracker, 'diagnosed')
    assert isinstance(tracker.diagnosed, ss.BoolArr)


@sc.timer()
def test_prep_excludes_hiv_positive():
    """STIDxPrEP must never enroll an agent who is already HIV-positive."""
    pars = sim_pars(sim=dict(n_agents=500, dur=5))
    sim = setup_sim(pars)
    sim.run()

    prep = sim.interventions.prep
    assert isinstance(prep, STIDxPrEP)

    # agents may acquire HIV *after* PrEP enrollment (PrEP isn't 100%),
    # but no agent should have been enrolled while already infected
    on_prep = prep.on_prep.uids
    if len(on_prep):
        ti_enroll = np.asarray(prep.ti_enrolled[on_prep])
        ti_infect = np.asarray(sim.diseases.hiv.ti_infected[on_prep])
        # NaN ti_infected means never infected -- that's fine
        infected_before = ti_infect <= ti_enroll
        infected_before[np.isnan(ti_infect)] = False
        assert not np.any(infected_before), \
            "No agent should be enrolled on PrEP after HIV infection"


if __name__ == '__main__':
    test_random_screening_init()
    test_diagnosis_tracker_sets_diagnosed()
    test_prep_excludes_hiv_positive()
