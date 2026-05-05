import parsimmon as pm
from hiv_core import sim_pars, setup_sim
import plotlib as pl

def run(pars, metadata):
    pars.sim.label = f"{metadata['group']}{metadata['sim_id']}"
    sim = setup_sim(pars)
    sim.run()
    return sim


pm = pm.ParameterSetManager(run, cache=True)


@pm.add
def base():
    return sim_pars()


@pm.add(extends=base)
def toy(ps):
    ps.add('Syndromic', {'screening': {'screening_rate': 0}})
    ps.add('Screening', {'screening': {'screening_rate': 0.5}})
    ps.add({'sim': {'rand_seed': ps.arange(0, 3)}})
    return ps


@pm.add(extends=toy)
def toy2(ps):
    ps.add('Syndromic', {'screening': {'screening_rate': 0}})
    ps.add('Screening', {'screening': {'screening_rate': 0.5}})
    ps.add({'sim': {'rand_seed': ps.arange(0, 3)}})
    return ps


@toy.analysis
def toy(results):
    pl.style()
    pl.prevalence(results).savefig('plots/prevalence.png')
    pl.incidence(results).savefig('plots/incidence.png')
    pl.diagnosis_histogram(results).savefig('plots/diagnosis_histogram.png')
    pl.incidence_histogram(results).savefig('plots/incidence_histogram.png')
    pl.prep_and_averted(results).savefig('plots/prep_and_averted.png')
    pl.infection_concentration(results).savefig('plots/infection_concentration.png')
    # pl.cascade_sankey(results).write_html('plots/cascade_sankey.html')
    pl.diagnosis_proportion(results).savefig('plots/diagnosis_proportion.png')
    pl.exposure_histogram(results).savefig('plots/exposure_histogram.png')


if __name__ == '__main__':
    results = pm.cli_run()
