"""
HIV-INSTEP Step 1: simulation builder.

Agent-based model with HIV + 4 bacterial STIs (NG, CT, Syphilis, TV) on a shared sexual network.

Configuration is managed through sim_pars(), which returns a nested
sc.objdict grouping parameters by subsystem. Each group maps directly
to a constructor. Callers mutate the pars object or pass overrides as
kwargs, then call setup_sim(pars).
"""

import numpy as np
import sciris as sc
import starsim as ss
import stisim as sti
from enroute import EdgeStructuredSexual, StructuredCondomUse


def hiv_undiagnosed(sim):
    return ~sim.diseases.hiv.diagnosed


def seeking_care(sim):
    uids = ss.uids()
    for name in ('ng', 'ct', 'tv', 'syph'):
        if name not in sim.diseases:
            continue
        dis = sim.diseases[name]
        if not hasattr(dis, 'ti_seeks_care'):
            continue
        uids = uids | (dis.symptomatic & (dis.ti_seeks_care == sim.ti)).uids
    return uids


class RandomScreening(ss.Intervention):
    """
    Random asymptomatic STI screening with POC diagnostics.

    Randomly selects agents at a configurable annual rate and tests them
    using per-disease sensitivity/specificity. Designed as an add-on to
    SymptomaticTesting: syndromic management handles care-seekers, while
    this intervention screens asymptomatic agents at facilities.

    No-op when screening_rate is 0.
    """

    def __init__(self, diseases=None, treatments=None, disease_treatment_map=None,
                 screening_rate=0.0, sens=None, spec=None,
                 start=None, stop=None, name=None, label=None):
        super().__init__(name=name, label=label)
        self.define_pars(
            sens=sens or {},
            spec=spec or {},
            sens_dist=ss.bernoulli(p=0),
            spec_dist=ss.bernoulli(p=0),
            screening_rate=screening_rate,
            screen_dist=ss.bernoulli(p=0),
        )

        self.diseases = diseases or []
        self.treatments = sc.tolist(treatments)
        self.disease_treatment_map = disease_treatment_map or {}
        self.start = start if start is not None else 0
        self.stop  = stop  if stop  is not None else np.inf

        self.define_states(
            ss.FloatArr('ti_tested'),
            ss.FloatArr('ti_referred'),
            ss.FloatArr('ti_dismissed'),
        )

    def init_pre(self, sim):
        super().init_pre(sim)
        if self.pars.screening_rate > 0:
            p = self.pars.screening_rate * self.t.dt_year
            self.pars.screen_dist.set(p=min(p, 1.0))

    def init_results(self):
        super().init_results()
        for dname in ('ng', 'ct', 'syph', 'tv'):
            for outcome in ('true_pos', 'false_pos', 'true_neg', 'false_neg'):
                self.define_results(ss.Result(f'screened_{outcome}_{dname}', dtype=int, label=f'Screening {outcome} ({dname})'))

    def step(self):
        if self.pars.screening_rate <= 0:
            return
        if not (self.start <= self.sim.now < self.stop):
            return

        sim = self.sim
        ti  = self.ti

        uids = self.pars.screen_dist.filter(sim.people.auids)
        self.ti_tested[uids] = ti

        if not len(uids):
            return

        treated_by_uid = np.zeros((len(uids), len(self.treatments)), dtype=bool)
        f_uids = sim.people.female[uids]
        m_uids = sim.people.male[uids]

        for disease in self.diseases:
            sens = self.pars.sens[disease.name]
            spec = self.pars.spec[disease.name]
            treatable   = disease.treatable[uids]
            susceptible = disease.susceptible[uids]

            p_sens = np.full(np.count_nonzero(treatable),   np.nan)
            p_spec = np.full(np.count_nonzero(susceptible), np.nan)

            inf_f = f_uids[treatable]
            sus_f = f_uids[susceptible]
            inf_m = m_uids[treatable]
            sus_m = m_uids[susceptible]

            p_sens[inf_f] = sens[0]
            p_spec[sus_f] = spec[0]
            if disease.name != 'bv':
                p_sens[inf_m] = sens[1]
                p_spec[sus_m] = spec[1]

            self.pars.sens_dist.set(p_sens)
            self.pars.spec_dist.set(p_spec)
            true_pos, false_neg = self.pars.sens_dist.split(uids[treatable])
            true_neg, false_pos = self.pars.spec_dist.split(uids[susceptible])
            treat_uids = true_pos | false_pos
            do_treat = np.isin(uids, treat_uids)

            disease.results['new_true_pos'][ti]  += len(true_pos)
            disease.results['new_false_pos'][ti] += len(false_pos)
            disease.results['new_true_neg'][ti]  += len(true_neg)
            disease.results['new_false_neg'][ti] += len(false_neg)

            self.results[f'screened_true_pos_{disease.name}'][ti]  += len(true_pos)
            self.results[f'screened_false_pos_{disease.name}'][ti] += len(false_pos)
            self.results[f'screened_true_neg_{disease.name}'][ti]  += len(true_neg)
            self.results[f'screened_false_neg_{disease.name}'][ti] += len(false_neg)

            tx = self.disease_treatment_map[disease.name]
            if tx is not None:
                tx_ind = self.treatments.index(tx)
                treated_by_uid[:, tx_ind] |= do_treat
                tx.eligibility = tx.eligibility | treat_uids

        referred_uids  = uids[treated_by_uid.any(axis=1)]
        dismissed_uids = uids.remove(referred_uids)
        self.ti_referred[referred_uids]   = ti
        self.ti_dismissed[dismissed_uids] = ti


class DiagnosisTracker(ss.Analyzer):
    """
    Track STI diagnoses for incidence analysis.

    Monitors one or more testing interventions' referrals each timestep
    and maintains per-agent diagnosis counts and a persistent ``diagnosed``
    flag.  Pure observation -- does not modify simulation state.
    """

    def __init__(self, testing=None):
        super().__init__(name='diagnosis_tracker')
        self.testing = sc.tolist(testing)
        self._events = []  # (uid_array, ti) per step with new diagnoses
        self.define_states(
            ss.BoolArr('diagnosed'),
            ss.FloatArr('ti_diagnosed'),
            ss.FloatArr('n_diagnoses'),
        )

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.Result('new_diagnoses_total', dtype=int, label='New STI diagnoses'),
        )

    def step(self):
        ti = self.ti
        newly_referred = ss.uids()
        for t in self.testing:
            newly_referred = newly_referred | (t.ti_referred == ti).uids

        if len(newly_referred):
            vals = self.n_diagnoses[newly_referred]
            self.n_diagnoses[newly_referred] = np.nan_to_num(vals, nan=0.0) + 1
            self._events.append((np.array(newly_referred), ti))

        new_dx = newly_referred.remove(self.diagnosed.uids)
        if len(new_dx):
            self.diagnosed[new_dx] = True
            self.ti_diagnosed[new_dx] = ti

    def update_results(self):
        super().update_results()
        self.results['new_diagnoses_total'][self.ti] = len((self.ti_diagnosed == self.ti).uids)


class InfectionTracker(ss.Analyzer):
    """
    Track per-agent STI infections for incidence analysis.

    Monitors ``ti_infected`` on each tracked disease every timestep and
    maintains a cumulative per-agent infection count, analogous to
    ``DiagnosisTracker`` for diagnoses.
    """

    def __init__(self, diseases=None):
        super().__init__(name='infection_tracker')
        self.tracked_diseases = diseases or []
        self._events = []  # (uid_array, ti) per step with new infections
        self.define_states(
            ss.FloatArr('n_infections'),
        )

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.Result('new_infections_total', dtype=int, label='New STI infections'),
        )

    def step(self):
        ti = self.ti
        for disease in self.tracked_diseases:
            disease_new = (disease.ti_infected == ti).uids
            if len(disease_new):
                vals = self.n_infections[disease_new]
                self.n_infections[disease_new] = np.nan_to_num(vals, nan=0.0) + 1
                self._events.append((np.array(disease_new), ti))

    def update_results(self):
        super().update_results()
        ti = self.ti
        total = sum(len((d.ti_infected == ti).uids) for d in self.tracked_diseases)
        self.results['new_infections_total'][ti] = total


class CascadeTracker(ss.Analyzer):
    """
    Track the care cascade for STI diseases per timestep.

    Records counts at each cascade step (infected, symptomatic, diagnosed via
    syndromic vs screening, treated, cured) for each bacterial STI. HIV is
    tracked separately. Reads from disease states and RandomScreening's
    per-disease results.
    """

    def __init__(self, diseases=None, screening=None, prep=None):
        super().__init__(name='cascade_tracker')
        self._diseases = diseases or []
        self._screening = screening
        self._prep = prep
        self._data = sc.objdict()

    def init_pre(self, sim):
        super().init_pre(sim)
        npts = self.t.npts
        disease_names = [d.name for d in self._diseases] + ['hiv']
        cascade_keys = (
            'infected', 'symptomatic',              # prevalence (stock)
            'new_infections', 'new_symptomatic',     # incidence (flow)
            'new_care_seekers',                      # care-seeking flow
            'dx_total', 'dx_screening',              # diagnosis flows (raw)
            'false_neg_total', 'screening_false_neg', # missed diagnoses (raw)
            'treated', 'cured',                      # treatment flows
        )
        for dname in disease_names:
            self._data[dname] = sc.objdict({key: np.zeros(npts, dtype=int) for key in cascade_keys})
        self._data['prep'] = sc.objdict({key: np.zeros(npts, dtype=int) for key in ('n_on_prep', 'new_on_prep')})

    def _screening_result(self, key, ti):
        """Get a per-disease screening result, or 0 if screening is absent."""
        if self._screening is not None and key in self._screening.results:
            return int(self._screening.results[key][ti])
        return 0

    def _count_syphilis_symptomatic(self, disease, ti):
        """Syphilis: new primary with visible chancre + new secondary with visible rash."""
        new_symp = 0
        if hasattr(disease, 'ti_primary') and hasattr(disease, 'primary'):
            newly_primary = disease.primary & (disease.ti_primary > ti - 1) & (disease.ti_primary <= ti)
            new_symp += len((newly_primary & disease.chancre_visible).uids)
        if hasattr(disease, 'ti_secondary') and hasattr(disease, 'secondary'):
            newly_secondary = disease.secondary & (disease.ti_secondary > ti - 1) & (disease.ti_secondary <= ti)
            new_symp += len((newly_secondary & disease.rash_visible).uids)
        return new_symp

    def step(self):
        sim = self.sim
        ti = sim.ti

        for disease in self._diseases:
            dname = disease.name
            d = self._data[dname]

            d['infected'][ti] = len(disease.infected.uids)
            if hasattr(disease, 'symptomatic'):
                d['symptomatic'][ti] = len(disease.symptomatic.uids)

            if 'new_infections' in disease.results:
                d['new_infections'][ti] = int(disease.results['new_infections'][ti])

            if 'new_symptomatic' in disease.results:
                d['new_symptomatic'][ti] = int(disease.results['new_symptomatic'][ti])
            elif hasattr(disease, 'chancre_visible'):
                d['new_symptomatic'][ti] = self._count_syphilis_symptomatic(disease, ti)

            if 'new_care_seekers' in disease.results:
                d['new_care_seekers'][ti] = int(disease.results['new_care_seekers'][ti])

            d['dx_total'][ti] = int(disease.results['new_true_pos'][ti])
            d['dx_screening'][ti] = self._screening_result(f'screened_true_pos_{dname}', ti)
            d['false_neg_total'][ti] = int(disease.results['new_false_neg'][ti])
            d['screening_false_neg'][ti] = self._screening_result(f'screened_false_neg_{dname}', ti)

            if hasattr(disease, 'ti_treated'):
                d['treated'][ti] = len((disease.ti_treated == ti).uids)
            if hasattr(disease, 'ti_recovered'):
                d['cured'][ti] = len((disease.ti_recovered == ti).uids)

        hiv = sim.diseases.hiv
        hd = self._data['hiv']
        hd['infected'][ti] = len(hiv.infected.uids)
        if 'new_infections' in hiv.results:
            hd['new_infections'][ti] = int(hiv.results['new_infections'][ti])
        if hasattr(hiv, 'symptomatic'):
            hd['symptomatic'][ti] = len(hiv.symptomatic.uids)
        if hasattr(hiv, 'ti_diagnosed'):
            hd['dx_total'][ti] = len((hiv.ti_diagnosed == ti).uids)
        if hasattr(hiv, 'on_art'):
            hd['treated'][ti] = len(hiv.on_art.uids)

        if self._prep is not None:
            self._data['prep']['n_on_prep'][ti] = len(self._prep.on_prep.uids)
            self._data['prep']['new_on_prep'][ti] = len((self._prep.ti_enrolled == ti).uids)

class ExposureTracker(ss.Analyzer):
    """
    Track per-agent unprotected sexual exposures to infected partners.

    At each timestep, walks the sexual network edges and counts partnerships
    where one partner is infected with a bacterial STI or HIV. Per-agent
    cumulative totals are stored in sti_exposures and hiv_exposures; per-step
    totals are stored in the result time series.

    Uses np.add.at() for vectorized accumulation so that agents with multiple
    infected partners are correctly counted more than once per step.
    """

    def __init__(self):
        super().__init__(name='exposure_tracker')
        self.define_states(
            ss.FloatArr('sti_exposures'),
            ss.FloatArr('hiv_exposures'),
        )

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.Result('new_sti_exposures', dtype=int, label='New STI exposures'),
            ss.Result('new_hiv_exposures', dtype=int, label='New HIV exposures'),
        )

    def step(self):
        sim = self.sim
        ti  = sim.ti

        sexual_net = sim.networks.get('structuredsexual')
        if sexual_net is None:
            return

        p1 = sexual_net.edges.p1
        p2 = sexual_net.edges.p2

        if len(p1) == 0:
            return

        n_raw = len(self.sti_exposures.raw)
        sti_step = np.zeros(n_raw, dtype=float)
        hiv_step = np.zeros(n_raw, dtype=float)

        for dname in ('ng', 'ct', 'syph', 'tv'):
            if dname not in sim.diseases:
                continue
            disease = sim.diseases[dname]
            inf_p1 = disease.infected[p1]
            inf_p2 = disease.infected[p2]
            np.add.at(sti_step, p2[inf_p1], 1)
            np.add.at(sti_step, p1[inf_p2], 1)

        if 'hiv' in sim.diseases:
            hiv = sim.diseases.hiv
            inf_p1 = hiv.infected[p1]
            inf_p2 = hiv.infected[p2]
            np.add.at(hiv_step, p2[inf_p1], 1)
            np.add.at(hiv_step, p1[inf_p2], 1)

        auids = sim.people.auids
        self.sti_exposures.raw[auids] = (
            np.nan_to_num(self.sti_exposures.raw[auids], nan=0.0) + sti_step[auids]
        )
        self.hiv_exposures.raw[auids] = (
            np.nan_to_num(self.hiv_exposures.raw[auids], nan=0.0) + hiv_step[auids]
        )

        self.results['new_sti_exposures'][ti] = int(sti_step[auids].sum())
        self.results['new_hiv_exposures'][ti] = int(hiv_step[auids].sum())


class STIDxPrEP(ss.Intervention):
    """
    STI-diagnosis-triggered PrEP enrollment.

    Monitors ``ti_referred`` on the supplied testing interventions each
    timestep.  Newly referred agents who are HIV-negative and not already
    on PrEP are enrolled and receive a per-timestep HIV susceptibility
    reduction (``rel_sus`` resets each step in starsim, so the reduction
    is re-applied every timestep for all enrolled agents).
    """

    def __init__(self, testing=None, pars=None, **kwargs):
        super().__init__(name='prep')
        self.define_pars(eff_prep=0.70)
        self.update_pars(pars, **kwargs)
        self.testing = sc.tolist(testing)
        self.define_states(
            ss.BoolArr('on_prep', label='On PrEP'),
            ss.FloatArr('ti_enrolled'),
        )

    def init_results(self):
        super().init_results()
        self.define_results(
            ss.Result('n_on_prep',  dtype=int, label='On PrEP'),
            ss.Result('new_on_prep', dtype=int, label='New PrEP enrollees'),
        )

    def step(self):
        sim = self.sim
        ti  = self.ti

        newly_referred = ss.uids()
        for t in self.testing:
            newly_referred = newly_referred | (t.ti_referred == ti).uids

        eligible = newly_referred.remove(sim.diseases.hiv.infected.uids)
        eligible = eligible.remove(self.on_prep.uids)
        if len(eligible):
            self.on_prep[eligible]    = True
            self.ti_enrolled[eligible] = ti

        # rel_sus resets to 1 each step, so re-apply every timestep
        on_prep_uids = self.on_prep.uids
        if len(on_prep_uids):
            sim.diseases.hiv.rel_sus[on_prep_uids] *= (1 - self.pars.eff_prep)

    def update_results(self):
        super().update_results()
        ti = self.ti
        self.results['n_on_prep'][ti]  = len(self.on_prep.uids)
        self.results['new_on_prep'][ti] = len((self.ti_enrolled == ti).uids)


def _deep_update(base, updates):
    for key, val in updates.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_update(base[key], val)
        else:
            base[key] = val
    return base


def sim_pars(**kwargs):
    """
    Build default simulation parameters; caller overrides are deep-merged.

    Each top-level group maps to a constructor or subsystem::

        pars = sim_pars(ct=dict(init_prev=0.08))
        pars = sim_pars(screening=dict(screening_rate=0.05))

    Or mutate after construction::

        pars = sim_pars()
        pars.hiv.init_prev = 0.10
        sim = setup_sim(pars)
    """
    pars = sc.objdict()

    pars.sim = sc.objdict(
        n_agents=10_000,
        start=1990,
        dur=40,
        dt=1 / 12,
        rand_seed=0,
        label=None,
    )

    pars.ng = sc.objdict(beta_m2f=0.10, rel_beta_f2m=0.5, init_prev=0.05)
    pars.ct = sc.objdict(beta_m2f=0.11, rel_beta_f2m=0.5, init_prev=0.04)
    pars.syph = sc.objdict(beta_m2f=0.18, rel_beta_f2m=0.5, init_prev=0.005)
    pars.tv = sc.objdict(beta_m2f=0.09, rel_beta_f2m=0.5, init_prev=0.05)
    pars.hiv = sc.objdict(beta_m2f=0.035, rel_beta_f2m=0.5, init_prev=0.05)

    pars.condoms = sc.objdict(
        condom_data={
            (0, 0): dict(year=[1990], val=[0.07]),
            (0, 1): dict(year=[1990], val=[0.15]),
            (1, 0): dict(year=[1990], val=[0.15]),
            (0, 2): dict(year=[1990], val=[0.20]),
            (2, 0): dict(year=[1990], val=[0.20]),
            (1, 1): dict(year=[1990], val=[0.25]),
            (1, 2): dict(year=[1990], val=[0.30]),
            (2, 1): dict(year=[1990], val=[0.30]),
            (2, 2): dict(year=[1990], val=[0.35]),
            ("fsw", "client"): dict(year=[1990], val=[0.55]),
        },
    )

    pars.syndromic = sc.objdict(
        sens=dict(ng=[0.70, 0.90], ct=[0.50, 0.70], tv=[0.60, 0.30], syph=[0.80, 0.80]),
        spec=dict(ng=[0.80, 0.80], ct=[0.80, 0.80], tv=[0.70, 0.70], syph=[0.85, 0.85]),
    )

    pars.screening = sc.objdict(
        sens=dict(ng=[0.95, 0.95], ct=[0.95, 0.95], tv=[0.90, 0.90], syph=[0.95, 0.95]),
        spec=dict(ng=[0.99, 0.99], ct=[0.99, 0.99], tv=[0.95, 0.95], syph=[0.99, 0.99]),
        screening_rate=0.02,
    )

    pars.ng_tx = sc.objdict(treat_eff=0.95)
    pars.ct_tx = sc.objdict(treat_eff=0.95)
    pars.syph_tx = sc.objdict(treat_eff=0.98)
    pars.tv_tx = sc.objdict(treat_eff=0.95)

    pars.hiv_test = sc.objdict(test_prob_data=0.3, start=2000)
    pars.art = sc.objdict(coverage=0.6)
    pars.prep = sc.objdict(eff_prep=0.70)

    pars.pregnancy = sc.objdict(fertility_rate=10)
    pars.deaths = sc.objdict(death_rate=10)

    for group, updates in kwargs.items():
        if group not in pars:
            raise KeyError(f"Unknown parameter group '{group}'; expected one of {list(pars.keys())}")
        if not isinstance(updates, dict):
            raise TypeError(f"Expected dict for group '{group}', got {type(updates).__name__}")
        _deep_update(pars[group], updates)

    return pars


def setup_sim(pars):
    """
    Build an HIV-INSTEP simulation from parameters.

    Args:
        pars: parameter object from sim_pars().

    Returns:
        ss.Sim: configured (but not run) simulation.
    """
    ng = sti.Gonorrhea(**pars.ng)
    ct = sti.Chlamydia(**pars.ct)
    tp = sti.Syphilis(**pars.syph)
    tv = sti.Trichomoniasis(**pars.tv)
    hiv = sti.HIV(**pars.hiv)
    diseases = [ng, ct, tp, tv, hiv]

    ng_tx = sti.GonorrheaTreatment(
        name='ng_tx',
        base_treat_eff=pars.ng_tx.treat_eff,
    )
    ct_tx = sti.STITreatment(
        diseases='ct', name='ct_tx', label='CT treatment',
        treat_eff=ss.bernoulli(p=pars.ct_tx.treat_eff),
    )
    syph_tx = sti.SyphTx(
        name='syph_tx',
        treat_eff=ss.bernoulli(p=pars.syph_tx.treat_eff),
    )
    tv_tx = sti.STITreatment(
        diseases='tv', name='tv_tx', label='TV treatment',
        treat_eff=ss.bernoulli(p=pars.tv_tx.treat_eff),
    )
    treatments = [ng_tx, ct_tx, syph_tx, tv_tx]

    condoms = StructuredCondomUse(condom_data=pars.condoms.condom_data)

    test_diseases = [ng, ct, tp, tv]
    disease_tx_map = {'ng': ng_tx, 'ct': ct_tx, 'syph': syph_tx, 'tv': tv_tx}

    syndromic_testing = sti.SymptomaticTesting(
        name='syndromic_testing',
        diseases=test_diseases,
        eligibility=seeking_care,
        treatments=treatments,
        disease_treatment_map=disease_tx_map,
        sens=pars.syndromic.sens,
        spec=pars.syndromic.spec,
        negative_treatments=[],
    )

    random_screening = RandomScreening(
        name='random_screening',
        diseases=test_diseases,
        treatments=treatments,
        disease_treatment_map=disease_tx_map,
        sens=pars.screening.sens,
        spec=pars.screening.spec,
        screening_rate=pars.screening.screening_rate,
    )

    testing = [syndromic_testing, random_screening]
    tracker           = DiagnosisTracker(testing=testing)
    infection_tracker = InfectionTracker(diseases=test_diseases)
    exposure_tracker  = ExposureTracker()
    prep              = STIDxPrEP(testing=testing, **pars.prep)
    cascade_tracker   = CascadeTracker(diseases=test_diseases, screening=random_screening, prep=prep)

    hiv_test = sti.HIVTest(name='hiv_test', eligibility=hiv_undiagnosed, **pars.hiv_test)
    art = sti.ART(**pars.art)

    connectors = [
        sti.hiv_ng(hiv, ng),
        sti.hiv_ct(hiv, ct),
        sti.hiv_tv(hiv, tv),
        sti.hiv_syph(hiv, tp),
    ]

    pregnancy = ss.Pregnancy(**pars.pregnancy)
    deaths = ss.Deaths(**pars.deaths)

    # intervention order matters: condoms → testing → treatment → PrEP → HIV test → ART
    interventions = [
        condoms, syndromic_testing, random_screening, *treatments,
        prep, hiv_test, art,
    ]

    analyzers = [tracker, infection_tracker, cascade_tracker, exposure_tracker, ss.infection_log()]

    sim = ss.Sim(
        n_agents=pars.sim.n_agents,
        start=pars.sim.start,
        dur=pars.sim.dur,
        dt=pars.sim.dt,
        rand_seed=pars.sim.rand_seed,
        label=pars.sim.label,
        diseases=diseases,
        networks=[EdgeStructuredSexual(), ss.MaternalNet()],
        demographics=[pregnancy, deaths],
        interventions=interventions,
        analyzers=analyzers,
        connectors=connectors,
    )
    sim.metadata = sc.objdict(pars=pars)
    return sim
